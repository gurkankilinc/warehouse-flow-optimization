"""Deterministic replay bundle builder and offline single-file HTML exporter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.replay.events import read_events
from src.replay.tracks import build_tracks, build_view_y_mapper

__all__ = [
    "GEOMETRY_NOTE",
    "build_replay_bundle",
    "write_replay_json",
    "render_replay_html",
    "export_replay_html",
]

GEOMETRY_NOTE = (
    "Middle cross-aisle gap is a drawing aid; "
    "all travel distances were computed on the unmodified simulation geometry."
)

_VIEWER_TEMPLATE = (
    Path(__file__).resolve().parents[2] / "app" / "viewer3d" / "viewer.html"
)
_BUNDLE_PLACEHOLDER = "__REPLAY_BUNDLE_JSON__"


def _staging_series(events: pd.DataFrame) -> list[list[float | int]]:
    rows = events[events["type"].isin(["ORDER_STAGED", "ORDER_LOADED"])].sort_values("seq")
    if rows.empty:
        return [[float(events["t_s"].min()) if not events.empty else 0.0, 0]]
    series: list[list[float | int]] = [[float(events["t_s"].min()), 0]]
    count = 0
    for r in rows.itertuples(index=False):
        count += 1 if r.type == "ORDER_STAGED" else -1
        count = max(count, 0)
        series.append([round(float(r.t_s), 3), int(count)])
    return series


def _truck_intervals(events: pd.DataFrame) -> list[dict[str, Any]]:
    tu_rows = events[events["tu_id"].notna()].sort_values("seq")
    if tu_rows.empty:
        return []
    trucks: list[dict[str, Any]] = []
    for tu_id in sorted(tu_rows["tu_id"].unique()):
        grp = tu_rows[tu_rows["tu_id"] == tu_id]
        arrived = grp[grp["type"] == "TU_ARRIVED"]
        docked = grp[grp["type"] == "TU_DOCKED"]
        loading = grp[grp["type"] == "LOADING_STARTED"]
        departed = grp[grp["type"] == "TU_DEPARTED"]
        loaded = grp[grp["type"] == "ORDER_LOADED"]
        missed = grp[grp["type"] == "ORDER_MISSED"]
        trucks.append(
            {
                "tu_id": str(tu_id),
                "door_id": str(docked["bin_id"].iloc[0]) if not docked.empty else None,
                "arrived_s": round(float(arrived["t_s"].iloc[0]), 3) if not arrived.empty else None,
                "docked_s": round(float(docked["t_s"].iloc[0]), 3) if not docked.empty else None,
                "loading_s": round(float(loading["t_s"].iloc[0]), 3) if not loading.empty else None,
                "departed_s": round(float(departed["t_s"].iloc[0]), 3) if not departed.empty else None,
                "orders_loaded": int(len(loaded)),
                "orders_missed": int(len(missed)),
            }
        )
    return trucks


def _miss_events(events: pd.DataFrame) -> list[dict[str, Any]]:
    missed = events[events["type"] == "ORDER_MISSED"].sort_values("seq")
    out: list[dict[str, Any]] = []
    for r in missed.itertuples(index=False):
        ex = json.loads(r.extra) if isinstance(r.extra, str) and r.extra else {}
        out.append(
            {
                "t_s": round(float(r.t_s), 3),
                "order_id": str(r.order_id),
                "tu_id": str(r.tu_id),
                "cause": str(ex.get("cause", "")),
                "new_tu_id": ex.get("new_tu_id"),
            }
        )
    return out


def build_replay_bundle(
    events: pd.DataFrame,
    layout: dict[str, Any],
    run_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert a contract-valid event log and layout into a deterministic replay bundle."""
    ordered = events.sort_values("seq").reset_index(drop=True)
    view_y = build_view_y_mapper(layout)
    visual = layout.get("visual", {})
    side_offset = float(visual.get("side_offset", 0.9))

    picks = ordered[(ordered["type"] == "TASK_CONFIRMED") & (ordered["wo_type"] == "PICK")]
    pick_counts = picks["bin_id"].value_counts().to_dict()

    bin_index: dict[str, int] = {}
    view_bins: list[dict[str, Any]] = []
    for idx, b in enumerate(layout.get("bins", [])):
        bid = str(b["bin_id"])
        bin_index[bid] = idx
        vx = float(b["x"]) + (-side_offset if b["side"] == "L" else side_offset)
        vy = view_y(float(b["y"]))
        view_bins.append(
            {
                "bin_id": bid,
                "section": str(b["storage_section"]),
                "aisle": int(b["aisle"]),
                "bay": int(b["bay"]),
                "side": str(b["side"]),
                "level": int(b["level"]),
                "x": round(vx, 3),
                "y": round(vy, 3),
                "z": round(float(b["z"]), 3),
                "total_picks": int(pick_counts.get(bid, 0)),
            }
        )

    bin_pick_events: list[list[float | int]] = []
    for r in picks.sort_values("seq").itertuples(index=False):
        bidx = bin_index.get(str(r.bin_id))
        if bidx is not None:
            bin_pick_events.append([round(float(r.t_s), 3), int(bidx)])

    view_cross = [
        {"name": str(c["name"]), "y": round(view_y(float(c["y"])), 3)}
        for c in layout.get("cross_aisles", [])
    ]
    view_doors = [
        {
            "bin_id": str(d["bin_id"]),
            "x": round(float(d["x"]), 3),
            "y": round(view_y(float(d["y"])), 3),
        }
        for d in layout.get("doors", [])
    ]
    st = layout["staging"]
    view_staging = {
        "bin_id": str(st["bin_id"]),
        "x": round(float(st["x"]), 3),
        "y": round(view_y(float(st["y"])), 3),
        "w": float(st.get("w", 9.0)),
        "d": float(st.get("d", 2.0)),
        "capacity_orders": int(st.get("capacity_orders", 300)),
    }
    rc = layout["receiving"]
    view_receiving = {
        "bin_id": str(rc["bin_id"]),
        "x": round(float(rc["x"]), 3),
        "y": round(view_y(float(rc["y"])), 3),
    }
    dk = layout["dock"]
    view_dock = {
        "x": round(float(dk["x"]), 3),
        "y": round(view_y(float(dk["y"])), 3),
    }

    t_min = round(float(ordered["t_s"].min()), 3) if not ordered.empty else 0.0
    t_max = round(float(ordered["t_s"].max()), 3) if not ordered.empty else 0.0

    tracks = build_tracks(ordered, layout)
    misses = _miss_events(ordered)
    shipped_n = int((ordered["type"] == "ORDER_SHIPPED").sum())
    created_n = int((ordered["type"] == "ORDER_CREATED").sum())

    return {
        "schema_version": int(layout.get("schema_version", 1)),
        "meta": dict(run_meta or {}),
        "geometry_note": GEOMETRY_NOTE,
        "t_min": t_min,
        "t_max": t_max,
        "layout": {
            "grid": layout["grid"],
            "visual": visual,
            "dock": view_dock,
            "cross_aisles": view_cross,
            "doors": view_doors,
            "staging": view_staging,
            "receiving": view_receiving,
            "bins": view_bins,
        },
        "bin_pick_events": bin_pick_events,
        "tracks": tracks,
        "trucks": _truck_intervals(ordered),
        "staging_series": _staging_series(ordered),
        "misses": misses,
        "kpis": {
            "orders_created": created_n,
            "orders_shipped": shipped_n,
            "miss_events": len(misses),
            "pick_tasks": len(bin_pick_events),
            "resources": len(tracks),
        },
    }


def write_replay_json(bundle: dict[str, Any], path: Path | str) -> Path:
    """Serialize ``replay.json`` deterministically."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(bundle, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return out


def render_replay_html(
    bundle: dict[str, Any],
    *,
    template_path: Path | str | None = None,
) -> str:
    """Render a self-contained single-file 3D replay HTML document as a string."""
    tpl_path = Path(template_path) if template_path is not None else _VIEWER_TEMPLATE
    template = tpl_path.read_text(encoding="utf-8")
    if _BUNDLE_PLACEHOLDER not in template:
        raise ValueError(f"Template {tpl_path} missing placeholder {_BUNDLE_PLACEHOLDER}")

    payload = json.dumps(bundle, sort_keys=True, separators=(",", ":")).replace(
        "</", "<\\/"
    )
    return template.replace(_BUNDLE_PLACEHOLDER, payload, 1)


def export_replay_html(
    bundle: dict[str, Any],
    output_path: Path | str,
    *,
    template_path: Path | str | None = None,
) -> Path:
    """Write a self-contained single-file 3D replay HTML viewer (no network required)."""
    rendered = render_replay_html(bundle, template_path=template_path)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(rendered, encoding="utf-8")
    return out


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Export replay.json and offline replay.html.")
    p.add_argument("input_dir", type=Path, help="Folder with events.parquet/.jsonl, layout.json, run_meta.json")
    p.add_argument("--out", type=Path, default=None, help="Output directory (defaults to input_dir)")
    return p


def main(argv: list[str] | None = None) -> None:
    args = _build_cli().parse_args(argv)
    in_dir: Path = args.input_dir
    out_dir: Path = args.out or in_dir

    ev_path = in_dir / "events.parquet"
    if not ev_path.exists():
        ev_path = in_dir / "events.jsonl"
    events = read_events(ev_path)
    layout = json.loads((in_dir / "layout.json").read_text(encoding="utf-8"))
    meta_path = in_dir / "run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    bundle = build_replay_bundle(events, layout, meta)
    json_path = write_replay_json(bundle, out_dir / "replay.json")
    html_path = export_replay_html(bundle, out_dir / "replay.html")
    print(f"Wrote {json_path} and {html_path}")


if __name__ == "__main__":
    main()
