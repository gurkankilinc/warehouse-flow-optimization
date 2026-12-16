"""Routing heuristic benchmark across cross-aisles and rolling re-slotting study.

Run with::

    python -m src.experiments.routing_reslotting_study --reps 5 --workers 1
    python -m src.experiments.routing_reslotting_study --fast
"""

from __future__ import annotations

import argparse
import dataclasses

import numpy as np
import pandas as pd

from config import CONFIG, REPORTS_DIR, WarehouseConfig
from src.experiments._parallel import run_tasks
from src.experiments.pipeline import load_or_build_context
from src.policies.reslotting import evaluate_rolling_reslotting
from src.policies.routing import (
    route_congestion_aware,
    route_nn_2opt,
    route_nn_or_opt,
    route_s_shape,
)
from src.simulation.warehouse import build_slots

__all__ = ["run_routing_benchmark", "run_reslotting_study", "main"]

_ROUTING_POLICIES = ("s_shape", "nn_2opt", "nn_or_opt", "congestion_aware")


def _routing_rep_worker(task: dict) -> list[dict]:
    rep = int(task["rep"])
    n_cross = int(task["n_cross_aisles"])
    tours_per_rep = int(task["tours_per_rep"])
    dock_x = float(task["dock_x"])
    cross_aisle_ys = tuple(task["cross_aisle_ys"])
    aisle_congestion = dict(task["aisle_congestion"])
    slot_x = np.asarray(task["slot_x"], dtype=float)
    slot_y = np.asarray(task["slot_y"], dtype=float)
    slot_weights = np.asarray(task["slot_weights"], dtype=float)
    seed = int(task["seed"]) + rep * 1009 + n_cross * 97

    rng = np.random.default_rng(seed)
    n_slots = len(slot_x)
    totals = {p: 0.0 for p in _ROUTING_POLICIES}

    for _ in range(tours_per_rep):
        n_stops = int(rng.integers(10, 38))
        idx = rng.choice(n_slots, size=n_stops, replace=False, p=slot_weights)
        sx = slot_x[idx]
        sy = slot_y[idx]

        _, d_s = route_s_shape(sx, sy, dock_x, cross_aisle_ys)
        _, d_2 = route_nn_2opt(sx, sy, dock_x, cross_aisle_ys)
        _, d_or = route_nn_or_opt(sx, sy, dock_x, cross_aisle_ys)
        _, d_cong = route_congestion_aware(
            sx, sy, dock_x, cross_aisle_ys, aisle_congestion=aisle_congestion
        )

        totals["s_shape"] += d_s
        totals["nn_2opt"] += d_2
        totals["nn_or_opt"] += d_or
        totals["congestion_aware"] += d_cong

    return [
        {
            "n_cross_aisles": n_cross,
            "rep": rep,
            "policy": policy,
            "total_distance_m": totals[policy],
            "n_tours": tours_per_rep,
        }
        for policy in _ROUTING_POLICIES
    ]


def run_routing_benchmark(
    *,
    n_reps: int = 5,
    max_workers: int = 1,
    fast: bool = False,
    slots: pd.DataFrame | None = None,
    wh_cfg: WarehouseConfig | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Compare routing heuristics across 1..4 cross aisles."""
    if wh_cfg is None:
        wh_cfg = (
            WarehouseConfig(n_aisles=8, bays_per_aisle=12, levels=2, cold_zone_aisles=(0, 1))
            if fast
            else CONFIG.warehouse
        )
    if slots is None:
        slots = build_slots(wh_cfg)

    slot_x = slots["x"].to_numpy(dtype=float)
    slot_y = slots["y"].to_numpy(dtype=float)
    raw_w = 1.0 / (1.0 + slots["dock_distance"].to_numpy(dtype=float) / 10.0)
    slot_weights = raw_w / raw_w.sum()

    unique_aisles = np.sort(np.unique(slot_x))
    aisle_congestion = {
        round(float(ax), 3): 1.0 + (0.35 if i % 3 == 0 else 0.10 if i < 3 else 0.0)
        for i, ax in enumerate(unique_aisles)
    }

    tours_per_rep = 20 if fast else 60
    tasks = [
        {
            "rep": rep,
            "n_cross_aisles": n_cross,
            "tours_per_rep": tours_per_rep,
            "dock_x": wh_cfg.dock_x,
            "cross_aisle_ys": dataclasses.replace(wh_cfg, n_cross_aisles=n_cross).cross_aisle_ys,
            "aisle_congestion": aisle_congestion,
            "slot_x": slot_x,
            "slot_y": slot_y,
            "slot_weights": slot_weights,
            "seed": seed,
        }
        for n_cross in (1, 2, 3, 4)
        for rep in range(n_reps)
    ]

    nested_rows = run_tasks(_routing_rep_worker, tasks, max_workers=max_workers)
    raw_df = pd.DataFrame([row for chunk in nested_rows for row in chunk])

    grouped = (
        raw_df.groupby(["n_cross_aisles", "policy"], sort=False, as_index=False)
        .agg(total_distance_m=("total_distance_m", "sum"), n_tours=("n_tours", "sum"))
    )
    grouped["mean_distance_m"] = grouped["total_distance_m"] / grouped["n_tours"]

    s_shape_means = grouped[grouped["policy"] == "s_shape"].set_index("n_cross_aisles")[
        "mean_distance_m"
    ]
    grouped["vs_s_shape_pct"] = (
        100.0
        * (grouped["mean_distance_m"] - grouped["n_cross_aisles"].map(s_shape_means))
        / grouped["n_cross_aisles"].map(s_shape_means)
    )

    return grouped[
        ["n_cross_aisles", "policy", "mean_distance_m", "vs_s_shape_pct", "n_tours"]
    ].reset_index(drop=True)


def _build_fast_reslotting_inputs(
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    wh_cfg = WarehouseConfig(n_aisles=6, bays_per_aisle=8, levels=2, cold_zone_aisles=(0,))
    slots = build_slots(wh_cfg)
    n_skus = 60
    catalog = pd.DataFrame(
        {
            "sku_id": [f"SKU-{i:03d}" for i in range(n_skus)],
            "is_cold": np.arange(n_skus) < 10,
            "is_heavy": rng.permutation(np.arange(n_skus) < 12),
        }
    )

    dates = pd.date_range("2024-01-01", periods=42, freq="D")
    rows = []
    for day_idx, dt in enumerate(dates):
        for i, sku in enumerate(catalog["sku_id"]):
            # Regime flip at day 14 so rolling re-slotting captures new fast movers.
            if day_idx < 14:
                lam = 35.0 if i < 15 else 2.0
            else:
                lam = 2.0 if i < 15 else (40.0 if i >= 45 else 3.0)
            rows.append(
                {
                    "date": dt,
                    "sku_id": sku,
                    "demand": float(rng.poisson(lam)),
                }
            )
    return pd.DataFrame(rows), catalog, slots


def run_reslotting_study(*, fast: bool = False) -> pd.DataFrame:
    """Evaluate rolling constrained re-slotting across move budgets."""
    if fast:
        daily_demand, catalog, slots = _build_fast_reslotting_inputs()
        return evaluate_rolling_reslotting(
            daily_demand,
            catalog,
            slots,
            start_day=14,
            eval_days=28,
            period_days=7,
            move_budgets=(0, 5, 15, 30, None),
        )

    context = load_or_build_context(verbose=False)
    tables = context.tables
    sim_cfg = CONFIG.simulation
    eval_start = int(context.window_start_day) + sim_cfg.training_days + sim_cfg.warmup_days
    return evaluate_rolling_reslotting(
        tables["daily_demand"],
        tables["sku_catalog"],
        tables["warehouse_slots"],
        start_day=eval_start,
        eval_days=sim_cfg.evaluation_days,
        period_days=7,
        move_budgets=(0, 25, 50, 150, None),
        walking_speed_mps=CONFIG.picking.walking_speed_mps,
        cross_aisle_ys=CONFIG.warehouse.cross_aisle_ys,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Routing heuristic benchmark and rolling re-slotting study."
    )
    parser.add_argument("--reps", type=int, default=5, help="Replications per cross-aisle count")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes")
    parser.add_argument("--fast", action="store_true", help="Run fast synthetic smoke configuration")
    args = parser.parse_args(argv)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    routing_df = run_routing_benchmark(
        n_reps=args.reps, max_workers=args.workers, fast=args.fast
    )
    routing_path = REPORTS_DIR / "routing_benchmark.csv"
    routing_df.to_csv(routing_path, index=False)

    reslot_df = run_reslotting_study(fast=args.fast)
    reslot_path = REPORTS_DIR / "reslotting_study.csv"
    reslot_df.to_csv(reslot_path, index=False)

    pd.set_option("display.width", 160)
    print("=== Routing Benchmark ===")
    print(routing_df.to_string(index=False))
    print("\n=== Rolling Re-Slotting Study ===")
    print(reslot_df.to_string(index=False))
    print(f"\nWritten {routing_path} and {reslot_path}")


if __name__ == "__main__":
    main()
