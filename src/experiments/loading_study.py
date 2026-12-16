"""Loading bottleneck sensitivity sweep and cross-trained flexible labor study.

Run with::

    python -m src.experiments.loading_study

The headline ablation showed that after fixing picking dispatch (triage), ~73% of
remaining missed trucks are caused on the loading dock. This experiment tests:

1. How the picking/loading miss split moves as ``n_load_teams`` sweeps 1..4.
2. Whether cross-training pickers to temporarily assist an overloaded dock
   recovers loading misses without adding headcount.
3. How ``staging_capacity_orders`` (100..300) affects backpressure on picking.
"""

from __future__ import annotations

import argparse
import dataclasses

import numpy as np
import pandas as pd
from scipy import stats

from config import CONFIG, REPORTS_DIR
from src.experiments._parallel import get_worker_tables, init_worker_tables, run_tasks
from src.experiments.pipeline import SCENARIOS, load_or_build_context
from src.simulation.engine import Policies, StochasticStreams, run_simulation

__all__ = ["run_loading_study", "summarise_loading"]


def _loading_worker(task: dict) -> dict:
    tables = get_worker_tables()
    sim_cfg = CONFIG.simulation
    picking_cfg = CONFIG.picking
    truck_cfg = dataclasses.replace(
        CONFIG.truck,
        n_load_teams=int(task["n_load_teams"]),
        staging_capacity_orders=int(task["staging_capacity"]),
    )
    spec = SCENARIOS[task["scenario"]]
    policies = Policies(
        slot_assignment=task["slot_assignment"],
        dispatch=spec["dispatch"],
        batching=spec["batching"],
        routing=spec["routing"],
        loading=spec["loading"],
        cross_train_loading=bool(task["cross_train"]),
        name=task["variant"],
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
        truck_cfg=truck_cfg,
    )
    kpis = dict(res.kpis)
    missed_pct = 100.0 * (1.0 - kpis["on_time_rate"])
    kpis["missed_pct"] = missed_pct
    kpis["picking_misses_per_100"] = missed_pct * kpis.get("miss_share__picking", 0.0)
    kpis["loading_misses_per_100"] = missed_pct * kpis.get("miss_share__loading", 0.0)
    return {
        "experiment": task["experiment"],
        "variant": task["variant"],
        "scenario": task["scenario"],
        "n_load_teams": int(task["n_load_teams"]),
        "staging_capacity": int(task["staging_capacity"]),
        "cross_train": bool(task["cross_train"]),
        "replication": int(task["replication"]),
        **kpis,
    }


def run_loading_study(
    context, n_replications: int = 3, max_workers: int = 8
) -> pd.DataFrame:
    tasks: list[dict] = []
    assigns = {
        "baseline": context.abc_assignment,
        "optimized": context.urgency_assignment,
    }
    w_start = int(context.window_start_day)
    default_staging = int(CONFIG.truck.staging_capacity_orders)

    # 1) Crew size sweep (baseline vs optimized)
    for teams in (1, 2, 3, 4):
        for scenario in ("baseline", "optimized"):
            for rep in range(n_replications):
                tasks.append(
                    {
                        "experiment": "crew_sweep",
                        "variant": f"{scenario} (teams={teams})",
                        "scenario": scenario,
                        "n_load_teams": teams,
                        "staging_capacity": default_staging,
                        "cross_train": False,
                        "replication": rep,
                        "slot_assignment": assigns[scenario],
                        "window_start_day": w_start,
                    }
                )

    # 2) Cross-trained flexible labor at n_load_teams = 2
    for rep in range(n_replications):
        tasks.append(
            {
                "experiment": "cross_train",
                "variant": "optimized + cross_train (teams=2)",
                "scenario": "optimized",
                "n_load_teams": 2,
                "staging_capacity": default_staging,
                "cross_train": True,
                "replication": rep,
                "slot_assignment": assigns["optimized"],
                "window_start_day": w_start,
            }
        )

    # 3) Staging capacity sweep for optimized at n_load_teams = 2 (300 already in crew_sweep)
    for cap in (100, 150, 200):
        for rep in range(n_replications):
            tasks.append(
                {
                    "experiment": "staging_sweep",
                    "variant": f"optimized (staging={cap})",
                    "scenario": "optimized",
                    "n_load_teams": 2,
                    "staging_capacity": cap,
                    "cross_train": False,
                    "replication": rep,
                    "slot_assignment": assigns["optimized"],
                    "window_start_day": w_start,
                }
            )

    print(
        f"  Dispatching {len(tasks)} runs across {min(max_workers, len(tasks))} workers...",
        flush=True,
    )
    rows = run_tasks(
        _loading_worker, tasks, max_workers=max_workers, init_fn=init_worker_tables
    )
    raw = pd.DataFrame(rows)
    for (exp, var), grp in raw.groupby(["experiment", "variant"], sort=False):
        print(
            f"  [{exp:<13}] {var:<36} on_time={grp['on_time_rate'].mean():.4f}  "
            f"pick_miss={grp['picking_misses_per_100'].mean():.2f}  "
            f"load_miss={grp['loading_misses_per_100'].mean():.2f}",
            flush=True,
        )
    return raw


def summarise_loading(raw: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "on_time_rate",
        "missed_pct",
        "picking_misses_per_100",
        "loading_misses_per_100",
        "mean_staging_dwell_h",
        "loading_window_used_pct",
        "loader_utilisation",
        "picker_utilisation",
        "cross_train_helps",
        "cross_train_picker_h",
    ]
    avail = [c for c in cols if c in raw.columns]
    summary = (
        raw.groupby(
            ["experiment", "variant", "n_load_teams", "staging_capacity", "cross_train"],
            sort=False,
        )[avail]
        .mean()
        .reset_index()
    )

    ref = raw[
        (raw["experiment"] == "crew_sweep")
        & (raw["scenario"] == "optimized")
        & (raw["n_load_teams"] == 2)
    ].set_index("replication")["on_time_rate"]

    ci_lo, ci_hi, deltas = [], [], []
    for _, srow in summary.iterrows():
        sub = raw[
            (raw["experiment"] == srow["experiment"])
            & (raw["variant"] == srow["variant"])
        ].set_index("replication")["on_time_rate"]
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

    summary["delta_vs_opt2_on_time"] = deltas
    summary["ci95_low"] = ci_lo
    summary["ci95_high"] = ci_hi
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Loading crew & cross-training study.")
    parser.add_argument("--reps", type=int, default=3, help="Replications per point")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes")
    args = parser.parse_args(argv)

    pd.set_option("display.width", 220)
    context = load_or_build_context()
    print(f"\nRunning loading study ({args.reps} replications, {args.workers} workers)...\n", flush=True)
    raw = run_loading_study(context, n_replications=args.reps, max_workers=args.workers)
    summary = summarise_loading(raw)

    print("\n" + "=" * 110)
    print("LOADING BOTTLENECK & CROSS-TRAINING SUMMARY")
    print("=" * 110)
    print(summary.round(4).to_string(index=False))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    raw.to_csv(REPORTS_DIR / "loading_study_raw.csv", index=False)
    summary.round(6).to_csv(REPORTS_DIR / "loading_study.csv", index=False)
    print(f"\nReports written to {REPORTS_DIR}")


if __name__ == "__main__":
    main()
