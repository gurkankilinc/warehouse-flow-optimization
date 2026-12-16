"""Multi-week frozen slotting forecast backtest and affinity slotting study.

Run with::

    python -m src.experiments.slotting_study

Answers two open questions from the README:

1. How well does the frozen multi-week demand forecast (what slotting actually
   consumes) rank SKUs compared with trailing-window naive rules?
2. Does co-occurrence / affinity slotting (grouping items frequently ordered
   together into the same aisles) reduce aisles per tour and walking distance
   compared with ABC and urgency slotting?
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import stats

from config import CONFIG, REPORTS_DIR
from src.experiments._parallel import get_worker_tables, init_worker_tables, run_tasks
from src.experiments.pipeline import load_or_build_context
from src.models.demand_forecast import evaluate_slotting_horizon
from src.policies.slotting import affinity_slotting, build_cooccurrence
from src.simulation.engine import Policies, StochasticStreams, run_simulation

__all__ = ["run_slotting_study", "summarise_slotting"]


def _slotting_worker(task: dict) -> dict:
    tables = get_worker_tables()
    sim_cfg = CONFIG.simulation
    streams = StochasticStreams.build(
        (sim_cfg.window_days + 2) * 86400.0,
        CONFIG.picking.n_pickers,
        sim_cfg.seed + 777 + int(task["replication"]) * CONFIG.experiment.replication_seed_offset,
        CONFIG.picking,
    )
    res = run_simulation(
        slots=tables["warehouse_slots"],
        catalog=tables["sku_catalog"],
        orders=tables["orders"],
        order_lines=tables["order_lines"],
        receipts=tables["putaway_receipts"],
        truck_schedule=tables["trucks"],
        policies=Policies(
            slot_assignment=task["slot_assignment"],
            name=f"{task['evacuation']}_{task['slotting']}",
            **task["stack_kw"],
        ),
        streams=streams,
        window_start_day=int(task["window_start_day"]),
    )
    return {
        "evacuation": task["evacuation"],
        "slotting": task["slotting"],
        "replication": int(task["replication"]),
        **res.kpis,
    }


def run_slotting_study(
    context, n_replications: int = 3, max_workers: int = 8
) -> tuple[pd.DataFrame, pd.DataFrame]:
    tables = context.tables
    sim_cfg = CONFIG.simulation
    origin_h = context.window_start_day * 24.0

    # 1) Multi-week frozen horizon forecast vs trailing naive rules
    horizon_df = evaluate_slotting_horizon(
        tables["daily_demand"],
        tables["sku_catalog"],
        cutoff_date=context.cutoff_date,
        horizon_days=sim_cfg.window_days,
        model=context.demand_model,
    )

    # 2) Build leakage-free co-occurrence matrix from training phase only
    cooc = build_cooccurrence(
        tables["orders"],
        tables["order_lines"],
        origin_h=origin_h,
        training_end_s=sim_cfg.training_end_s,
    )

    catalog = tables["sku_catalog"]
    slots = tables["warehouse_slots"]
    urgency_scores = (
        context.forecast_visits.reindex(catalog["sku_id"], fill_value=0.0).to_numpy(float)
        * (
            1.0
            + CONFIG.policy.urgency_beta
            * context.urgency_share.reindex(catalog["sku_id"], fill_value=0.0).to_numpy(float)
        )
    )

    assignments = {
        "abc": context.abc_assignment,
        "urgency": context.urgency_assignment,
        "affinity_0.3": affinity_slotting(catalog, slots, urgency_scores, cooc, alpha=0.3),
        "affinity_0.5": affinity_slotting(catalog, slots, urgency_scores, cooc, alpha=0.5),
        "affinity_0.7": affinity_slotting(catalog, slots, urgency_scores, cooc, alpha=0.7),
    }

    evacuation_stacks = {
        "baseline_evac": dict(dispatch="edd", batching="sequential", routing="s_shape", loading="fifo"),
        "optimized_evac": dict(dispatch="triage", batching="savings", routing="nn_2opt", loading="triage"),
    }

    tasks: list[dict] = []
    for stack_name, stack_kw in evacuation_stacks.items():
        for slot_name, assign in assignments.items():
            for rep in range(n_replications):
                tasks.append(
                    {
                        "evacuation": stack_name,
                        "slotting": slot_name,
                        "replication": rep,
                        "slot_assignment": assign,
                        "stack_kw": stack_kw,
                        "window_start_day": int(context.window_start_day),
                    }
                )

    print(
        f"  Dispatching {len(tasks)} runs across {min(max_workers, len(tasks))} workers...",
        flush=True,
    )
    rows = run_tasks(
        _slotting_worker, tasks, max_workers=max_workers, init_fn=init_worker_tables
    )
    raw = pd.DataFrame(rows)
    for (evac, slot), grp in raw.groupby(["evacuation", "slotting"], sort=False):
        print(
            f"  {evac:<15} {slot:<13} "
            f"on_time={grp['on_time_rate'].mean():.4f}  "
            f"dist/line={grp['distance_per_line_m'].mean():.2f} m  "
            f"aisles/tour={grp['mean_aisles_per_tour'].mean():.2f}",
            flush=True,
        )

    return horizon_df, raw


def summarise_slotting(raw: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "on_time_rate",
        "distance_per_line_m",
        "mean_tour_distance_m",
        "mean_aisles_per_tour",
        "picker_utilisation",
    ]
    summary = (
        raw.groupby(["evacuation", "slotting"], sort=False)[metrics]
        .mean()
        .reset_index()
    )

    ci_rows = []
    for _, srow in summary.iterrows():
        evac = srow["evacuation"]
        slot = srow["slotting"]
        base = raw[(raw["evacuation"] == evac) & (raw["slotting"] == "abc")].set_index("replication")
        cur = raw[(raw["evacuation"] == evac) & (raw["slotting"] == slot)].set_index("replication")

        d_dist = cur["distance_per_line_m"] - base["distance_per_line_m"]
        d_ot = cur["on_time_rate"] - base["on_time_rate"]
        n = len(d_dist)
        t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
        sem_dist = float(d_dist.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        sem_ot = float(d_ot.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        ci_rows.append(
            {
                "delta_on_time": float(d_ot.mean()),
                "on_time_ci95_low": float(d_ot.mean() - t_crit * sem_ot),
                "on_time_ci95_high": float(d_ot.mean() + t_crit * sem_ot),
                "delta_dist_per_line": float(d_dist.mean()),
                "dist_ci95_low": float(d_dist.mean() - t_crit * sem_dist),
                "dist_ci95_high": float(d_dist.mean() + t_crit * sem_dist),
            }
        )
    return pd.concat([summary, pd.DataFrame(ci_rows)], axis=1)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Slotting horizon backtest and affinity study.")
    parser.add_argument("--reps", type=int, default=3, help="Replications per slotting policy")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes")
    args = parser.parse_args(argv)

    pd.set_option("display.width", 220)
    context = load_or_build_context()
    print(f"\nRunning slotting study ({args.reps} replications, {args.workers} workers)...\n", flush=True)
    horizon_df, raw = run_slotting_study(
        context, n_replications=args.reps, max_workers=args.workers
    )
    summary = summarise_slotting(raw)

    print("\n" + "=" * 96)
    print("SLOTTING HORIZON BACKTEST (FROZEN FORECAST vs TRAILING NAIVE)")
    print("=" * 96)
    print(horizon_df.round(4).to_string(index=False))

    print("\n" + "=" * 116)
    print("SLOTTING POLICY SIMULATION SUMMARY (PAIRED vs ABC)")
    print("=" * 116)
    print(summary.round(4).to_string(index=False))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    horizon_df.round(6).to_csv(REPORTS_DIR / "slotting_horizon_backtest.csv", index=False)
    raw.to_csv(REPORTS_DIR / "slotting_study_raw.csv", index=False)
    summary.round(6).to_csv(REPORTS_DIR / "slotting_study.csv", index=False)
    print(f"\nReports written to {REPORTS_DIR}")


if __name__ == "__main__":
    main()
