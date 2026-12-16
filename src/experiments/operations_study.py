"""Operational realism study: planned waves, zone picking, shared labor, replenishment.

Run with::

    python -m src.experiments.operations_study

Evaluates operational extensions on top of the optimised evacuation stack
(``triage`` dispatch + ``savings`` batching + ``nn_2opt`` routing +
``triage`` loading + ``urgency`` slotting) using paired common-random-number
replications against ``baseline_opt``.
"""

from __future__ import annotations

import argparse
import dataclasses
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from config import CONFIG, REPORTS_DIR, SimulationConfig
from src.experiments._parallel import get_worker_tables, init_worker_tables, run_tasks
from src.experiments.pipeline import load_or_build_context
from src.simulation.engine import Policies, StochasticStreams, run_simulation

__all__ = ["OPERATIONS_SCENARIOS", "run_operations_study", "summarise_operations"]

OPERATIONS_SCENARIOS: dict[str, dict[str, Any]] = {
    "baseline_opt": {},
    "planned_waves_4x": {"wave_schedule_h": (6.0, 10.0, 14.0, 18.0)},
    "planned_waves_2x": {"wave_schedule_h": (6.0, 14.0)},
    "zone_picking_2z": {"zone_picking": True, "n_zones": 2},
    "shared_labor": {"shared_putaway_labor": True},
    "replenishment": {"replenishment_enabled": True},
    "realistic_combined": {
        "wave_schedule_h": (6.0, 10.0, 14.0, 18.0),
        "shared_putaway_labor": True,
        "replenishment_enabled": True,
    },
}


def _operations_worker(task: dict) -> dict:
    tables = get_worker_tables()
    sim_cfg: SimulationConfig = task["sim_cfg"]
    picking_cfg = CONFIG.picking
    policies = Policies(
        slot_assignment=task["slot_assignment"],
        dispatch="triage",
        batching="savings",
        routing="nn_2opt",
        loading="triage",
        name=task["scenario"],
        **task["policy_kw"],
    )
    streams = StochasticStreams.build(
        (sim_cfg.window_days + 2) * 86400.0,
        picking_cfg.n_pickers,
        sim_cfg.seed + 777 + int(task["replication"]) * CONFIG.experiment.replication_seed_offset,
        picking_cfg,
    )
    res = run_simulation(
        slots=tables["warehouse_slots"],
        catalog=tables["sku_catalog"],
        orders=tables["orders"],
        order_lines=tables["order_lines"],
        receipts=tables["putaway_receipts"],
        truck_schedule=tables["trucks"],
        policies=policies,
        streams=streams,
        window_start_day=int(task["window_start_day"]),
        sim_cfg=sim_cfg,
        picking_cfg=picking_cfg,
    )
    return {
        "scenario": task["scenario"],
        "replication": int(task["replication"]),
        **res.kpis,
    }


def run_operations_study(
    context,
    n_replications: int = 3,
    max_workers: int = 1,
    *,
    fast: bool = False,
) -> pd.DataFrame:
    sim_cfg = (
        dataclasses.replace(CONFIG.simulation, training_days=7, warmup_days=2, evaluation_days=7)
        if fast
        else CONFIG.simulation
    )
    w_start = int(context.window_start_day)
    tasks: list[dict] = []
    for scenario, policy_kw in OPERATIONS_SCENARIOS.items():
        for rep in range(n_replications):
            tasks.append(
                {
                    "scenario": scenario,
                    "policy_kw": dict(policy_kw),
                    "replication": rep,
                    "slot_assignment": context.urgency_assignment,
                    "window_start_day": w_start,
                    "sim_cfg": sim_cfg,
                }
            )

    print(
        f"  Dispatching {len(tasks)} runs across {min(max_workers, len(tasks))} worker(s)...",
        flush=True,
    )
    rows = run_tasks(
        _operations_worker, tasks, max_workers=max_workers, init_fn=init_worker_tables
    )
    raw = pd.DataFrame(rows)
    for scenario, grp in raw.groupby("scenario", sort=False):
        print(
            f"  {scenario:<22} "
            f"on_time={grp['on_time_rate'].mean():.4f}  "
            f"dist/line={grp['distance_per_line_m'].mean():.2f} m  "
            f"replen={grp['replenishment_tasks'].mean():.1f}  "
            f"consol={grp['consolidation_events'].mean():.1f}  "
            f"shared_pa_h={grp['shared_putaway_hours'].mean():.2f}",
            flush=True,
        )
    return raw


def summarise_operations(raw: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "on_time_rate",
        "staged_on_time_rate",
        "distance_per_line_m",
        "mean_orders_per_tour",
        "picker_utilisation",
        "mean_staging_dwell_h",
        "replenishment_tasks",
        "consolidation_events",
        "shared_putaway_hours",
        "putaway_wait_mean_s",
    ]
    avail = [c for c in cols if c in raw.columns]
    summary = raw.groupby("scenario", sort=False)[avail].mean().reset_index()

    ref = raw[raw["scenario"] == "baseline_opt"].set_index("replication")["on_time_rate"]
    deltas, ci_lo, ci_hi = [], [], []
    for _, srow in summary.iterrows():
        sub = raw[raw["scenario"] == srow["scenario"]].set_index("replication")["on_time_rate"]
        diff = (sub - ref).dropna()
        n = len(diff)
        if n > 1:
            sem = float(diff.std(ddof=1) / np.sqrt(n))
            t_crit = float(stats.t.ppf(0.975, df=n - 1))
            m = float(diff.mean())
            deltas.append(m)
            ci_lo.append(m - t_crit * sem)
            ci_hi.append(m + t_crit * sem)
        else:
            m = float(diff.mean()) if n == 1 else 0.0
            deltas.append(m)
            ci_lo.append(m)
            ci_hi.append(m)

    summary["delta_vs_baseline_opt_on_time"] = deltas
    summary["ci95_low"] = ci_lo
    summary["ci95_high"] = ci_hi
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Operational realism study (waves, zone picking, shared labor, replenishment)."
    )
    parser.add_argument("--reps", type=int, default=3, help="Replications per scenario")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes")
    parser.add_argument("--fast", action="store_true", help="Run shorter fast horizon")
    args = parser.parse_args(argv)

    pd.set_option("display.width", 220)
    context = load_or_build_context()
    print(
        f"\nRunning operations study ({args.reps} replications, {args.workers} worker(s)"
        f"{', fast' if args.fast else ''})...\n",
        flush=True,
    )
    raw = run_operations_study(
        context, n_replications=args.reps, max_workers=args.workers, fast=args.fast
    )
    summary = summarise_operations(raw)

    print("\n" + "=" * 110)
    print("OPERATIONAL REALISM SUMMARY")
    print("=" * 110)
    print(summary.round(4).to_string(index=False))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    raw.to_csv(REPORTS_DIR / "operations_study_raw.csv", index=False)
    summary.round(6).to_csv(REPORTS_DIR / "operations_study.csv", index=False)
    print(f"\nReports written to {REPORTS_DIR}")


if __name__ == "__main__":
    main()
