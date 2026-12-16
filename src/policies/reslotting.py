"""Constrained warehouse re-slotting with physical relocation labor accounting.

Re-slotting is only worthwhile when the expected reduction in future picking
travel outweighs the physical labor of moving stock between slots. This module
computes exact relocation walking times, solves budget- and net-benefit-
constrained re-slotting toward a target layout, and evaluates rolling periodic
re-slotting without future demand leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.policies.slotting import abc_slotting, assign_slots, assignment_cost
from src.utils.geometry import travel_distance_matrix

__all__ = [
    "compute_relocation_moves",
    "constrained_reslotting",
    "evaluate_rolling_reslotting",
]

_MOVE_COLUMNS = [
    "sku_id",
    "old_slot_id",
    "new_slot_id",
    "move_distance_m",
    "relocation_time_s",
]
_BATCH_SIZE = 200


def _empty_moves_df(*, with_saving: bool = False) -> pd.DataFrame:
    cols = _MOVE_COLUMNS + (["expected_travel_saved_m"] if with_saving else [])
    df = pd.DataFrame(columns=cols)
    for col in ("move_distance_m", "relocation_time_s"):
        df[col] = df[col].astype(float)
    if with_saving:
        df["expected_travel_saved_m"] = df["expected_travel_saved_m"].astype(float)
    return df


def compute_relocation_moves(
    old_assignment: pd.DataFrame,
    new_assignment: pd.DataFrame,
    slots: pd.DataFrame,
    *,
    setup_s: float = 45.0,
    handling_s: float = 30.0,
    walking_speed_mps: float = 1.2,
    cross_aisle_ys=None,
) -> pd.DataFrame:
    """Compute physical moves and labor time between two slot assignments."""
    if walking_speed_mps <= 0:
        raise ValueError("walking_speed_mps must be positive")

    old_sub = old_assignment[["sku_id", "slot_id"]].rename(columns={"slot_id": "old_slot_id"})
    new_sub = new_assignment[["sku_id", "slot_id"]].rename(columns={"slot_id": "new_slot_id"})
    merged = old_sub.merge(new_sub, on="sku_id", how="inner")
    moved = merged[merged["old_slot_id"] != merged["new_slot_id"]].reset_index(drop=True)

    if moved.empty:
        return _empty_moves_df(with_saving=False)

    slot_coords = slots.set_index("slot_id")[["x", "y"]]
    old_xy = slot_coords.loc[moved["old_slot_id"]]
    new_xy = slot_coords.loc[moved["new_slot_id"]]

    old_x = old_xy["x"].to_numpy(dtype=float)
    old_y = old_xy["y"].to_numpy(dtype=float)
    new_x = new_xy["x"].to_numpy(dtype=float)
    new_y = new_xy["y"].to_numpy(dtype=float)

    n = len(moved)
    move_dist = np.empty(n, dtype=float)
    for start in range(0, n, _BATCH_SIZE):
        end = min(start + _BATCH_SIZE, n)
        b = end - start
        xs = np.concatenate([old_x[start:end], new_x[start:end]])
        ys = np.concatenate([old_y[start:end], new_y[start:end]])
        mat = travel_distance_matrix(xs, ys, cross_aisle_ys)
        idx = np.arange(b)
        move_dist[start:end] = mat[idx, b + idx]

    reloc_time = setup_s + move_dist / walking_speed_mps + handling_s
    return pd.DataFrame(
        {
            "sku_id": moved["sku_id"].to_numpy(),
            "old_slot_id": moved["old_slot_id"].to_numpy(),
            "new_slot_id": moved["new_slot_id"].to_numpy(),
            "move_distance_m": move_dist,
            "relocation_time_s": reloc_time,
        }
    )


def constrained_reslotting(
    old_assignment: pd.DataFrame,
    catalog: pd.DataFrame,
    slots: pd.DataFrame,
    scores: np.ndarray,
    *,
    max_moves: int | None = None,
    min_net_saving_m: float = 0.0,
    relocation_cost_m_equiv: float = 100.0,
    walking_speed_mps: float = 1.2,
    cross_aisle_ys=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select and apply net-beneficial slot relocations within ``max_moves``."""
    scores_arr = np.asarray(scores, dtype=float)
    n_skus = len(catalog)
    if scores_arr.shape != (n_skus,):
        raise ValueError(f"scores must have shape ({n_skus},), got {scores_arr.shape}")

    sku_ids = catalog["sku_id"].to_numpy()
    slot_ids = slots["slot_id"].to_numpy()
    slot_id_to_idx = {sid: i for i, sid in enumerate(slot_ids)}

    old_map = old_assignment.set_index("sku_id")["slot_id"]
    if not set(sku_ids).issubset(old_map.index):
        raise ValueError("old_assignment must contain every SKU in catalog")

    assigned_slot_ids = old_map.loc[sku_ids].to_numpy()
    if pd.Series(assigned_slot_ids).nunique() != n_skus:
        raise ValueError("old_assignment must map SKUs to unique slots")

    try:
        sku_to_slot = np.array([slot_id_to_idx[sid] for sid in assigned_slot_ids], dtype=int)
    except KeyError as exc:
        raise ValueError(f"Unknown slot_id in old_assignment: {exc}") from exc

    sku_cold = catalog["is_cold"].to_numpy(dtype=bool)
    sku_heavy = catalog["is_heavy"].to_numpy(dtype=bool)
    slot_cold = slots["is_cold"].to_numpy(dtype=bool)
    slot_ground = slots["is_ground"].to_numpy(dtype=bool)
    slot_dist = slots["dock_distance"].to_numpy(dtype=float)

    if not np.all(sku_cold == slot_cold[sku_to_slot]):
        raise ValueError("old_assignment violates cold-zone exclusivity")
    if not np.all(~sku_heavy | slot_ground[sku_to_slot]):
        raise ValueError("old_assignment violates heavy-SKU ground-level constraint")

    if max_moves is not None and max_moves <= 0:
        return old_assignment.copy(), _empty_moves_df(with_saving=True)

    target_df = assign_slots(catalog, slots, scores_arr)
    target_map = target_df.set_index("sku_id")["slot_id"]
    target_slot = np.array([slot_id_to_idx[sid] for sid in target_map.loc[sku_ids]], dtype=int)

    n_slots = len(slots)
    slot_to_sku = np.full(n_slots, -1, dtype=int)
    slot_to_sku[sku_to_slot] = np.arange(n_skus, dtype=int)
    orig_slot = sku_to_slot.copy()

    moved = np.zeros(n_skus, dtype=bool)
    remaining = n_skus if max_moves is None else int(max_moves)
    tol = min_net_saving_m + 1e-9

    while remaining >= 1:
        best_net = tol
        best_action: tuple[str, int, int] | None = None

        unmoved = ~moved
        vacant = slot_to_sku == -1

        # 1-moves: move unmoved SKU to the closest feasible vacant slot in its bucket.
        if np.any(vacant) and np.any(unmoved):
            for cold_flag in (True, False):
                for heavy_flag in (True, False):
                    bucket_skus = np.flatnonzero(
                        unmoved & (sku_cold == cold_flag) & (sku_heavy == heavy_flag)
                    )
                    if bucket_skus.size == 0:
                        continue
                    feas_vac = vacant & (slot_cold == cold_flag)
                    if heavy_flag:
                        feas_vac = feas_vac & slot_ground
                    vac_idxs = np.flatnonzero(feas_vac)
                    if vac_idxs.size == 0:
                        continue
                    best_vac = int(vac_idxs[int(np.argmin(slot_dist[vac_idxs]))])
                    saved = scores_arr[bucket_skus] * (
                        slot_dist[sku_to_slot[bucket_skus]] - slot_dist[best_vac]
                    )
                    nets = saved - relocation_cost_m_equiv
                    top_local = int(np.argmax(nets))
                    if nets[top_local] > best_net:
                        best_net = float(nets[top_local])
                        best_action = ("move", int(bucket_skus[top_local]), best_vac)

        # 2-swaps: swap unmoved SKU u with occupant v of u's target slot if feasible.
        if remaining >= 2:
            cand_u = np.flatnonzero(unmoved & (sku_to_slot != target_slot))
            if cand_u.size > 0:
                tu = target_slot[cand_u]
                occ_v = slot_to_sku[tu]
                valid = (occ_v >= 0) & (occ_v != cand_u)
                if np.any(valid):
                    cu = cand_u[valid]
                    cv = occ_v[valid]
                    cu_slots = sku_to_slot[cu]
                    cv_slots = sku_to_slot[cv]
                    feasible_swap = (
                        ~moved[cv]
                        & (sku_cold[cv] == slot_cold[cu_slots])
                        & (~sku_heavy[cv] | slot_ground[cu_slots])
                        & (sku_cold[cu] == slot_cold[cv_slots])
                        & (~sku_heavy[cu] | slot_ground[cv_slots])
                    )
                    if np.any(feasible_swap):
                        cu = cu[feasible_swap]
                        cv = cv[feasible_swap]
                        du = slot_dist[sku_to_slot[cu]]
                        dv = slot_dist[sku_to_slot[cv]]
                        saved = scores_arr[cu] * (du - dv) + scores_arr[cv] * (dv - du)
                        nets = saved - 2.0 * relocation_cost_m_equiv
                        top_idx = int(np.argmax(nets))
                        if nets[top_idx] > best_net:
                            best_net = float(nets[top_idx])
                            best_action = ("swap", int(cu[top_idx]), int(cv[top_idx]))

        if best_action is None:
            break

        kind, a, b = best_action
        if kind == "move":
            old_s = int(sku_to_slot[a])
            slot_to_sku[old_s] = -1
            slot_to_sku[b] = a
            sku_to_slot[a] = b
            moved[a] = True
            remaining -= 1
        else:
            sa = int(sku_to_slot[a])
            sb = int(sku_to_slot[b])
            slot_to_sku[sa] = b
            slot_to_sku[sb] = a
            sku_to_slot[a] = sb
            sku_to_slot[b] = sa
            moved[a] = True
            moved[b] = True
            remaining -= 2

    applied = pd.DataFrame(
        {
            "sku_id": sku_ids,
            "slot_id": slot_ids[sku_to_slot],
            "score": scores_arr,
        }
    )
    moves_df = compute_relocation_moves(
        old_assignment,
        applied,
        slots,
        walking_speed_mps=walking_speed_mps,
        cross_aisle_ys=cross_aisle_ys,
    )
    if moves_df.empty:
        moves_df["expected_travel_saved_m"] = pd.Series(dtype=float)
    else:
        sku_idx_map = {sid: i for i, sid in enumerate(sku_ids)}
        moved_idxs = np.array([sku_idx_map[sid] for sid in moves_df["sku_id"]], dtype=int)
        moves_df["expected_travel_saved_m"] = scores_arr[moved_idxs] * (
            slot_dist[orig_slot[moved_idxs]] - slot_dist[sku_to_slot[moved_idxs]]
        )

    return applied, moves_df


def evaluate_rolling_reslotting(
    daily_demand: pd.DataFrame,
    catalog: pd.DataFrame,
    slots: pd.DataFrame,
    *,
    start_day: int,
    eval_days: int,
    period_days: int = 7,
    move_budgets: tuple[int | None, ...] = (0, 25, 50, 150, None),
    relocation_cost_m_equiv: float = 100.0,
    walking_speed_mps: float = 1.2,
    cross_aisle_ys=None,
) -> pd.DataFrame:
    """Evaluate rolling periodic re-slotting across move budgets without future leakage."""
    dd = daily_demand.copy()
    dd["_dt"] = pd.to_datetime(dd["date"])
    unique_dates = np.sort(dd["_dt"].unique())
    if start_day < 0 or start_day >= len(unique_dates):
        raise ValueError(f"start_day={start_day} out of range for {len(unique_dates)} dates")

    eval_end_idx = min(start_day + eval_days, len(unique_dates))
    start_ts = pd.Timestamp(unique_dates[start_day])
    initial_assignment = abc_slotting(catalog, slots, dd, as_of=start_ts)
    sku_ids = catalog["sku_id"]

    # Precompute leakage-free trailing 14-day scores and realised period demand.
    periods: list[tuple[np.ndarray, np.ndarray]] = []
    for p_start_idx in range(start_day, eval_end_idx, period_days):
        p_end_idx = min(p_start_idx + period_days, eval_end_idx)
        p_start = pd.Timestamp(unique_dates[p_start_idx])
        lookback_start = p_start - pd.Timedelta(days=14)

        hist_mask = (dd["_dt"] >= lookback_start) & (dd["_dt"] < p_start)
        hist_totals = dd.loc[hist_mask].groupby("sku_id")["demand"].sum()
        scores = hist_totals.reindex(sku_ids, fill_value=0.0).to_numpy(dtype=float)

        period_dates = unique_dates[p_start_idx:p_end_idx]
        realised_totals = dd.loc[dd["_dt"].isin(period_dates)].groupby("sku_id")["demand"].sum()
        realised = realised_totals.reindex(sku_ids, fill_value=0.0).to_numpy(dtype=float)
        periods.append((scores, realised))

    def _run_budget(budget: int | None) -> dict[str, object]:
        current = initial_assignment.copy()
        pick_travel_m = 0.0
        total_moves = 0
        relocation_labor_h = 0.0

        for scores, realised in periods:
            current, moves = constrained_reslotting(
                current,
                catalog,
                slots,
                scores,
                max_moves=budget,
                relocation_cost_m_equiv=relocation_cost_m_equiv,
                walking_speed_mps=walking_speed_mps,
                cross_aisle_ys=cross_aisle_ys,
            )
            pick_travel_m += assignment_cost(current, slots, realised)
            total_moves += len(moves)
            if not moves.empty:
                relocation_labor_h += float(moves["relocation_time_s"].sum()) / 3600.0

        return {
            "move_budget": budget,
            "policy": "static" if budget == 0 else ("unlimited" if budget is None else f"budget_{budget}"),
            "pick_travel_m": pick_travel_m,
            "total_moves": total_moves,
            "relocation_labor_h": relocation_labor_h,
        }

    records = [_run_budget(b) for b in move_budgets]
    static_rows = [r for r in records if r["move_budget"] == 0]
    static_travel_m = static_rows[0]["pick_travel_m"] if static_rows else _run_budget(0)["pick_travel_m"]

    for rec in records:
        saved_m = float(static_travel_m) - float(rec["pick_travel_m"])
        saved_h = saved_m / walking_speed_mps / 3600.0
        net_h = saved_h - float(rec["relocation_labor_h"])
        rec["pick_travel_saved_m"] = saved_m
        rec["pick_time_saved_h"] = saved_h
        rec["net_time_saved_h"] = net_h
        rec["net_positive"] = bool(net_h > 0.0)

    return pd.DataFrame(records)
