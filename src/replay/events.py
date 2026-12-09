"""Event logger, pick-time reconstruction, and window slicing for simulation replay."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.replay.contract import (
    EVENT_COLUMNS,
    SCHEMA_VERSION,
    validate_events,
    validate_layout,
)
from src.replay.layout import write_layout
from src.utils.geometry import travel_distance

__all__ = [
    "EventLogger",
    "reconstruct_pick_times",
    "slice_event_window",
    "write_event_bundle",
    "read_events",
]


def _clean_str(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, float) and np.isnan(val):
        return None
    text = str(val)
    return text if text != "" else None


def _clean_extra(extra: dict[str, Any] | str | None) -> str | None:
    if extra is None:
        return None
    if isinstance(extra, str):
        return extra if extra != "" else None
    return json.dumps(extra, separators=(",", ":"), sort_keys=True)


class EventLogger:
    """Append-only event log accumulator.

    Never yields in SimPy and never draws from any RNG, so turning logging on
    or off leaves simulated KPIs and result tables bit-for-bit identical.
    """

    def __init__(self) -> None:
        self._records: list[tuple[float, int, dict[str, Any]]] = []

    def __len__(self) -> int:
        return len(self._records)

    def emit(
        self,
        t_s: float,
        event_type: str,
        *,
        actor_kind: str,
        actor_id: str,
        order_id: str | None = None,
        inbound_id: str | None = None,
        wo_id: str | None = None,
        wt_id: str | None = None,
        wo_type: str | None = None,
        tu_id: str | None = None,
        bin_id: str | None = None,
        dst_bin_id: str | None = None,
        product_id: str | None = None,
        qty: int | None = None,
        derived: bool = False,
        extra: dict[str, Any] | str | None = None,
    ) -> None:
        t_val = float(t_s)
        idx = len(self._records)
        rec: dict[str, Any] = {
            "seq": 0,
            "t_s": t_val,
            "type": str(event_type),
            "actor_kind": _clean_str(actor_kind),
            "actor_id": _clean_str(actor_id),
            "order_id": _clean_str(order_id),
            "inbound_id": _clean_str(inbound_id),
            "wo_id": _clean_str(wo_id),
            "wt_id": _clean_str(wt_id),
            "wo_type": _clean_str(wo_type),
            "tu_id": _clean_str(tu_id),
            "bin_id": _clean_str(bin_id),
            "dst_bin_id": _clean_str(dst_bin_id),
            "product_id": _clean_str(product_id),
            "qty": int(qty) if qty is not None else pd.NA,
            "derived": bool(derived),
            "extra": _clean_extra(extra),
        }
        self._records.append((t_val, idx, rec))

    def to_dataframe(self) -> pd.DataFrame:
        """Sort by ``(t_s, emission_idx)``, assign ``seq = 0..n-1``, and return DataFrame."""
        if not self._records:
            df = pd.DataFrame(columns=list(EVENT_COLUMNS))
            df["seq"] = df["seq"].astype("int64")
            df["t_s"] = df["t_s"].astype("float64")
            df["qty"] = df["qty"].astype("Int64")
            df["derived"] = df["derived"].astype("bool")
            return df

        ordered = sorted(self._records, key=lambda item: (item[0], item[1]))
        rows = [item[2] for item in ordered]
        df = pd.DataFrame(rows, columns=list(EVENT_COLUMNS))
        df["seq"] = np.arange(len(df), dtype=np.int64)
        df["t_s"] = df["t_s"].astype("float64")
        df["qty"] = pd.array(df["qty"].tolist(), dtype="Int64")
        df["derived"] = df["derived"].astype("bool")

        for col, dtype in EVENT_COLUMNS.items():
            if dtype == "string":
                df[col] = df[col].where(df[col].notna(), None)
        return df


def reconstruct_pick_times(
    start_s: float,
    duration_s: float,
    stop_x: Sequence[float],
    stop_y: Sequence[float],
    *,
    dock_x: float,
    cross_aisle_ys: Sequence[float],
    walking_speed_mps: float,
    per_line_time_s: float,
) -> list[float]:
    """Reconstruct stop confirmation timestamps inside a pick tour (contract Section 3.3).

    raw_i   = d_i / v + h
    raw_end = d_back / v
    k       = D / (sum(raw_i) + raw_end)
    t_i     = t0 + k * (raw_1 + ... + raw_i)
    """
    n = len(stop_x)
    if n == 0:
        return []

    v = max(float(walking_speed_mps), 1e-9)
    h = float(per_line_time_s)
    px, py = float(dock_x), 0.0

    raw_legs: list[float] = []
    for x, y in zip(stop_x, stop_y):
        d = travel_distance(px, py, float(x), float(y), cross_aisle_ys)
        raw_legs.append(d / v + h)
        px, py = float(x), float(y)

    d_back = travel_distance(px, py, float(dock_x), 0.0, cross_aisle_ys)
    raw_end = d_back / v
    total_raw = sum(raw_legs) + raw_end

    if total_raw <= 1e-9:
        step = float(duration_s) / (n + 1)
        return [float(start_s) + step * i for i in range(1, n + 1)]

    k = float(duration_s) / total_raw
    times: list[float] = []
    cum = 0.0
    for raw_i in raw_legs:
        cum += raw_i
        times.append(float(start_s) + k * cum)
    return times


def slice_event_window(
    events: pd.DataFrame,
    window_start_s: float,
    window_end_s: float,
    *,
    rebase_time: bool = True,
) -> pd.DataFrame:
    """Extract a contract-valid sub-window of events (e.g. one week from a 111-day run).

    Pulls in prerequisite earlier events (``ORDER_CREATED``, ``ORDER_RELEASED``,
    ``TU_ARRIVED``, ``TU_DOCKED``, ``WO_STARTED``) and closes any started warehouse
    orders so the sliced log still passes ``validate_events``.
    """
    if events.empty:
        return events.copy()

    in_window = (events["t_s"] >= window_start_s) & (events["t_s"] <= window_end_s)
    keep = in_window.copy()

    # Expand until every referenced wo_id / order_id / tu_id has its required context.
    while True:
        prev_count = int(keep.sum())

        # 1) Keep every warehouse order touched in full (WO_STARTED .. WO_FINISHED).
        wos = set(events.loc[keep & events["wo_id"].notna(), "wo_id"])
        if wos:
            keep |= events["wo_id"].isin(wos)

        # 2) For any order touched in the selection, keep its earlier events (<= max_seq).
        orders = events.loc[keep & events["order_id"].notna(), ["order_id", "seq"]]
        if not orders.empty:
            max_seq_by_order = orders.groupby("order_id")["seq"].max()
            for oid, max_seq in max_seq_by_order.items():
                keep |= (events["order_id"] == oid) & (events["seq"] <= max_seq)

        # 3) For any truck touched, keep its earlier arrival/docking/loading events.
        tus = events.loc[keep & events["tu_id"].notna(), ["tu_id", "seq"]]
        if not tus.empty:
            max_seq_by_tu = tus.groupby("tu_id")["seq"].max()
            for tid, max_seq in max_seq_by_tu.items():
                keep |= (events["tu_id"] == tid) & (events["seq"] <= max_seq) & (
                    events["type"].isin(["TU_ARRIVED", "TU_DOCKED", "LOADING_STARTED"])
                )

        if int(keep.sum()) == prev_count:
            break

    sliced = events.loc[keep].copy().sort_values("seq").reset_index(drop=True)
    if rebase_time and not sliced.empty:
        sliced["t_s"] = sliced["t_s"] - float(window_start_s)
    sliced["seq"] = np.arange(len(sliced), dtype=np.int64)
    for col, dtype in EVENT_COLUMNS.items():
        if dtype == "string":
            sliced[col] = sliced[col].where(sliced[col].notna(), None)
    return sliced[list(EVENT_COLUMNS)]


def read_events(path: Path | str) -> pd.DataFrame:
    """Read ``events.parquet`` or ``events.jsonl`` with contract dtypes."""
    p = Path(path)
    if p.suffix.lower() == ".jsonl":
        df = pd.read_json(p, lines=True, dtype=False)
    else:
        df = pd.read_parquet(p)

    for col in EVENT_COLUMNS:
        if col not in df.columns:
            df[col] = None
    df = df[list(EVENT_COLUMNS)].copy()
    df["seq"] = df["seq"].astype("int64")
    df["t_s"] = df["t_s"].astype("float64")
    df["qty"] = df["qty"].astype("Int64")
    df["derived"] = df["derived"].astype("bool")
    for col, dtype in EVENT_COLUMNS.items():
        if dtype == "string":
            df[col] = df[col].where(df[col].notna(), None)
    return df


def write_event_bundle(
    out_dir: Path | str,
    events: pd.DataFrame,
    layout: dict[str, Any],
    *,
    run_id: str,
    scenario: str,
    seed: int,
    window_start_s: float,
    window_end_s: float,
    synthetic: bool = True,
) -> dict[str, Path]:
    """Validate and write ``events.parquet``, ``layout.json``, and ``run_meta.json``."""
    problems = validate_layout(layout) + validate_events(events, layout)
    if problems:
        raise ValueError("Event bundle violates contract: " + "; ".join(problems))

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    events_path = dest / "events.parquet"
    events.to_parquet(events_path, index=False)

    layout_path = write_layout(layout, dest / "layout.json")

    meta = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "scenario": scenario,
        "seed": int(seed),
        "window_start_s": float(window_start_s),
        "window_end_s": float(window_end_s),
        "n_events": int(len(events)),
        "synthetic": bool(synthetic),
    }
    meta_path = dest / "run_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    return {"events": events_path, "layout": layout_path, "meta": meta_path}
