"""ML-3 SLA-risk calibration, on-policy retraining, and richer queue-state study.

Run with::

    python -m src.experiments.ml3_study

Tests whether fixing the two diagnosed flaws of ML-3 — poor probability
calibration (Brier 0.117 vs 0.080) and off-policy distribution shift (trained
under EDD, evaluated under triage) — turns SLA-risk escalation into a real
end-to-end improvement over plain triage.
"""

from __future__ import annotations

import argparse
import dataclasses

import numpy as np
import pandas as pd
from scipy import stats

from config import CONFIG, REPORTS_DIR
from src.experiments._parallel import get_worker_tables, init_worker_tables, run_tasks
from src.experiments.pipeline import load_or_build_context
from src.models.sla_risk import build_training_set, evaluate_sla_risk
from src.simulation.engine import Policies, StochasticStreams, run_simulation

__all__ = ["run_ml3_study"]


def _snapshot_worker(task: dict) -> pd.DataFrame:
    tables = get_worker_tables()
    sim_cfg = CONFIG.simulation
    if task["on_policy"]:
        pol = Policies(
            slot_assignment=task["slot_assignment"],
            dispatch="triage",
            batching="savings",
            routing="nn_2opt",
            loading="triage",
            name="on_policy_train",
        )
    else:
        pol = Policies(slot_assignment=task["slot_assignment"], name="off_policy_train")

    run = run_simulation(
        slots=tables["warehouse_slots"],
        catalog=tables["sku_catalog"],
        orders=tables["orders"],
        order_lines=tables["order_lines"],
        receipts=tables["putaway_receipts"],
        truck_schedule=tables["trucks"],
        policies=pol,
        streams=StochasticStreams.build(
            (sim_cfg.window_days + 2) * 86400.0,
            CONFIG.picking.n_pickers,
            sim_cfg.seed + 777,
            CONFIG.picking,
        ),
        window_start_day=int(task["window_start_day"]),
        log_risk_snapshots=True,
    )
    return build_training_set(run.risk_snapshots, run.orders, train_end_s=sim_cfg.training_end_s)


def _ml3_e2e_worker(task: dict) -> dict:
    tables = get_worker_tables()
    sim_cfg = CONFIG.simulation
    model = task["risk_model"]
    pol = Policies(
        slot_assignment=task["slot_assignment"],
        dispatch="triage" if model is None else "risk_aware",
        batching="savings",
        routing="nn_2opt",
        loading="triage",
        pick_time_model=task["pick_time_model"] if model is not None else None,
        risk_model=model,
        name=task["variant"],
    )
    pol_cfg = dataclasses.replace(CONFIG.policy, risk_escalation_threshold=float(task["threshold"]))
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
        policies=pol,
        streams=streams,
        window_start_day=int(task["window_start_day"]),
        policy_cfg=pol_cfg,
    )
    return {
        "variant": task["variant"],
        "replication": int(task["replication"]),
        "on_time_rate": res.kpis["on_time_rate"],
        "missed_pct": 100.0 * (1.0 - res.kpis["on_time_rate"]),
        "distance_per_line_m": res.kpis["distance_per_line_m"],
        "mean_tardiness_h": res.kpis["mean_tardiness_h"],
    }


def run_ml3_study(
    context, n_replications: int = 3, max_workers: int = 8
) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("  Collecting off-policy and on-policy training snapshots...", flush=True)
    snap_tasks = [
        {
            "on_policy": False,
            "slot_assignment": context.abc_assignment,
            "window_start_day": int(context.window_start_day),
        },
        {
            "on_policy": True,
            "slot_assignment": context.urgency_assignment,
            "window_start_day": int(context.window_start_day),
        },
    ]
    off_data, on_data = run_tasks(
        _snapshot_worker,
        snap_tasks,
        max_workers=min(max_workers, 2),
        init_fn=init_worker_tables,
    )

    configs = [
        ("offpolicy_raw", off_data, None, False),
        ("offpolicy_isotonic", off_data, "isotonic", False),
        ("offpolicy_sigmoid", off_data, "sigmoid", False),
        ("onpolicy_raw", on_data, None, True),
        ("onpolicy_isotonic", on_data, "isotonic", True),
        ("onpolicy_sigmoid", on_data, "sigmoid", True),
    ]

    offline_rows: list[dict] = []
    models = {}
    for label, data, cal, ext in configs:
        model, report = evaluate_sla_risk(
            data, calibrate=cal, use_extended_features=ext
        )
        models[label] = model
        lgb_row = report[report["model"] == "lightgbm"].iloc[0].to_dict()
        slack_row = report[report["model"] == "slack_only"].iloc[0].to_dict()
        offline_rows.append(
            {
                "variant": label,
                "policy_source": "on_policy" if ext else "off_policy",
                "calibration": cal or "none",
                "extended_features": ext,
                "roc_auc_pooled": lgb_row["roc_auc_pooled"],
                "roc_auc_within": lgb_row["roc_auc_within_decision"],
                "average_precision": lgb_row["average_precision"],
                "brier": lgb_row["brier"],
                "slack_brier": slack_row["brier"],
                "positive_rate": lgb_row["positive_rate"],
            }
        )
        print(
            f"  offline {label:<20} "
            f"AUC_w={lgb_row['roc_auc_within_decision']:.4f}  "
            f"AP={lgb_row['average_precision']:.4f}  "
            f"Brier={lgb_row['brier']:.4f} (slack {slack_row['brier']:.4f})",
            flush=True,
        )

    # End-to-end simulation on optimized stack: plain triage vs risk models
    e2e_specs: list[tuple[str, object | None, float]] = [("triage_baseline", None, 0.35)]
    for label, model in models.items():
        e2e_specs.append((f"{label}@thr=0.35", model, 0.35))
    for label in ("offpolicy_isotonic", "onpolicy_isotonic", "onpolicy_sigmoid"):
        e2e_specs.append((f"{label}@thr=0.50", models[label], 0.50))

    tasks: list[dict] = []
    for label, model, thr in e2e_specs:
        for rep in range(n_replications):
            tasks.append(
                {
                    "variant": label,
                    "risk_model": model,
                    "threshold": thr,
                    "replication": rep,
                    "slot_assignment": context.urgency_assignment,
                    "pick_time_model": context.pick_time_model,
                    "window_start_day": int(context.window_start_day),
                }
            )

    print(
        f"  Dispatching {len(tasks)} E2E runs across {min(max_workers, len(tasks))} workers...",
        flush=True,
    )
    e2e_rows = run_tasks(
        _ml3_e2e_worker, tasks, max_workers=max_workers, init_fn=init_worker_tables
    )
    raw_e2e = pd.DataFrame(e2e_rows)
    for label, grp in raw_e2e.groupby("variant", sort=False):
        print(f"  e2e     {label:<32} on_time={grp['on_time_rate'].mean():.4f}", flush=True)

    base = raw_e2e[raw_e2e["variant"] == "triage_baseline"].set_index("replication")["on_time_rate"]
    summary = (
        raw_e2e.groupby("variant", sort=False)[
            ["on_time_rate", "missed_pct", "distance_per_line_m", "mean_tardiness_h"]
        ]
        .mean()
        .reset_index()
    )
    deltas, lo_l, hi_l = [], [], []
    for v in summary["variant"]:
        cur = raw_e2e[raw_e2e["variant"] == v].set_index("replication")["on_time_rate"]
        diff = cur - base
        n = len(diff)
        sem = float(diff.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
        m = float(diff.mean())
        deltas.append(m)
        lo_l.append(m - t_crit * sem)
        hi_l.append(m + t_crit * sem)
    summary["delta_vs_triage"] = deltas
    summary["ci95_low"] = lo_l
    summary["ci95_high"] = hi_l

    return pd.DataFrame(offline_rows), summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="ML-3 calibration and on-policy retraining study.")
    parser.add_argument("--reps", type=int, default=3, help="Replications per E2E variant")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes")
    args = parser.parse_args(argv)

    pd.set_option("display.width", 220)
    context = load_or_build_context()
    print(f"\nRunning ML-3 calibration & on-policy study ({args.reps} replications, {args.workers} workers)...\n", flush=True)
    offline_df, e2e_df = run_ml3_study(
        context, n_replications=args.reps, max_workers=args.workers
    )

    print("\n" + "=" * 108)
    print("ML-3 OFFLINE EVALUATION (CALIBRATION & ON-POLICY SNAPSHOTS)")
    print("=" * 108)
    print(offline_df.round(4).to_string(index=False))

    print("\n" + "=" * 108)
    print("ML-3 END-TO-END SIMULATION (vs PLAIN TRIAGE)")
    print("=" * 108)
    print(e2e_df.round(4).to_string(index=False))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    offline_df.round(6).to_csv(REPORTS_DIR / "ml3_study_offline.csv", index=False)
    e2e_df.round(6).to_csv(REPORTS_DIR / "ml3_study_e2e.csv", index=False)
    print(f"\nReports written to {REPORTS_DIR}")


if __name__ == "__main__":
    main()
