"""Phase 6 bottleneck remediation and B2C-vs-B2B demand profile studies.

Run with::

    python -m src.experiments.profile_and_bottleneck_study --reps 3 --workers 1

Produces:
    reports/bottleneck_remediation.csv   (Study A: zone balancing, proactive (s,S) replen)
    reports/b2c_vs_b2b_study.csv         (Study B: B2B wholesale vs B2C e-commerce baskets)
"""

from __future__ import annotations

import argparse
import dataclasses
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from config import CONFIG, REPORTS_DIR, DemandConfig, SimulationConfig, TruckConfig
from src.calibration.fit_parameters import CalibrationParams, load_calibration
from src.experiments._parallel import get_worker_tables, init_worker_tables, run_tasks
from src.experiments.pipeline import load_or_build_context
from src.policies.slotting import abc_slotting
from src.simulation.catalog import build_catalog
from src.simulation.engine import Policies, StochasticStreams, run_simulation
from src.simulation.orders import generate_demand_and_orders
from src.simulation.trucks import build_truck_schedule
from src.simulation.warehouse import build_slots

__all__ = [
    "BOTTLENECK_SCENARIOS",
    "PROFILE_POLICIES",
    "run_bottleneck_remediation_study",
    "run_b2c_vs_b2b_study",
    "summarise_bottleneck_remediation",
    "summarise_b2c_vs_b2b",
]

BOTTLENECK_SCENARIOS: dict[str, dict[str, Any]] = {
    "baseline_opt": {},
    "zone_contiguous_2z": {
        "zone_picking": True,
        "n_zones": 2,
        "zone_strategy": "contiguous",
    },
    "zone_balanced_2z": {
        "zone_picking": True,
        "n_zones": 2,
        "zone_strategy": "load_balanced",
    },
    "replen_reactive": {
        "replenishment_enabled": True,
        "proactive_replenishment": False,
    },
    "replen_proactive_sS": {
        "replenishment_enabled": True,
        "proactive_replenishment": True,
        "pick_face_capacity_units": 120.0,
        "replenishment_threshold_ratio": 0.45,
    },
    "smart_ops_combined": {
        "zone_picking": True,
        "n_zones": 2,
        "zone_strategy": "load_balanced",
        "replenishment_enabled": True,
        "proactive_replenishment": True,
        "pick_face_capacity_units": 120.0,
        "replenishment_threshold_ratio": 0.45,
        "cross_train_loading": True,
    },
}

PROFILE_POLICIES: dict[str, dict[str, Any]] = {
    "baseline": {
        "dispatch": "edd",
        "batching": "sequential",
        "routing": "s_shape",
        "loading": "fifo",
    },
    "triage_only": {
        "dispatch": "triage",
        "batching": "sequential",
        "routing": "s_shape",
        "loading": "fifo",
    },
    "batch_route_only": {
        "dispatch": "edd",
        "batching": "savings",
        "routing": "nn_or_opt",
        "loading": "fifo",
    },
    "full_optimised": {
        "dispatch": "triage",
        "batching": "savings",
        "routing": "nn_or_opt",
        "loading": "triage",
        "cross_train_loading": True,
    },
}


# ----------------------------------------------------------------------
# Study A: Bottleneck remediation
# ----------------------------------------------------------------------


def _bottleneck_worker(task: dict[str, Any]) -> dict[str, Any]:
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


def summarise_bottleneck_remediation(raw: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "on_time_rate",
        "distance_per_line_m",
        "mean_orders_per_tour",
        "picker_utilisation",
        "replenishment_tasks",
        "proactive_replenishments",
        "stockout_replenishments",
        "consolidation_events",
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


def run_bottleneck_remediation_study(
    context,
    n_replications: int = 3,
    max_workers: int = 1,
    *,
    fast: bool = False,
) -> pd.DataFrame:
    sim_cfg = (
        dataclasses.replace(CONFIG.simulation, training_days=7, warmup_days=2, evaluation_days=5)
        if fast
        else CONFIG.simulation
    )
    w_start = int(context.window_start_day)
    tasks: list[dict[str, Any]] = []
    for scenario, policy_kw in BOTTLENECK_SCENARIOS.items():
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
        f"  [Study A] Dispatching {len(tasks)} runs across "
        f"{min(max_workers, len(tasks))} worker(s)...",
        flush=True,
    )
    rows = run_tasks(
        _bottleneck_worker, tasks, max_workers=max_workers, init_fn=init_worker_tables
    )
    raw = pd.DataFrame(rows)
    for scenario, grp in raw.groupby("scenario", sort=False):
        print(
            f"    {scenario:<22} "
            f"on_time={grp['on_time_rate'].mean():.4f}  "
            f"dist/line={grp['distance_per_line_m'].mean():.2f} m  "
            f"replen={grp['replenishment_tasks'].mean():.1f} "
            f"(pro={grp['proactive_replenishments'].mean():.1f}, "
            f"so={grp['stockout_replenishments'].mean():.1f})  "
            f"consol={grp['consolidation_events'].mean():.1f}",
            flush=True,
        )
    return summarise_bottleneck_remediation(raw)


# ----------------------------------------------------------------------
# Study B: B2C e-commerce vs B2B wholesale demand profiles
# ----------------------------------------------------------------------


def _make_b2c_calibration(base: CalibrationParams) -> CalibrationParams:
    """Create a small-basket B2C e-commerce calibration clone (1-4 lines, 1-3 units)."""
    # Exact 500-point quantile grids:
    # lines: 42% 1, 34% 2, 16% 3, 8% 4  -> mean = 1.90
    # units: 76% 1, 18% 2,  6% 3        -> mean = 1.30
    lines_q = [1.0] * 210 + [2.0] * 170 + [3.0] * 80 + [4.0] * 40
    units_q = [1.0] * 380 + [2.0] * 90 + [3.0] * 30
    return dataclasses.replace(
        base,
        source_name="B2C e-commerce synthetic small-basket profile",
        lines_per_order_quantiles=lines_q,
        units_per_line_quantiles=units_q,
        lines_per_order_mean=float(np.mean(lines_q)),
        units_per_line_mean=float(np.mean(units_q)),
    )


def _build_profile_dataset(
    profile: str,
    *,
    base_cal: CalibrationParams,
    slots: pd.DataFrame,
    sim_cfg: SimulationConfig,
    fast: bool,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    history_days = 28

    if profile == "B2B_wholesale":
        cal = base_cal
        demand_cfg: DemandConfig = dataclasses.replace(
            CONFIG.demand,
            history_days=history_days,
            base_orders_per_day=200.0,
        )
        truck_cfg: TruckConfig = dataclasses.replace(
            CONFIG.truck,
            truck_capacity_orders=100,
            staging_capacity_orders=300,
            load_setup_per_order_s=14.0,
        )
    elif profile == "B2C_ecommerce":
        cal = _make_b2c_calibration(base_cal)
        demand_cfg = dataclasses.replace(
            CONFIG.demand,
            history_days=history_days,
            base_orders_per_day=650.0,
        )
        truck_cfg = dataclasses.replace(
            CONFIG.truck,
            truck_capacity_orders=350,
            staging_capacity_orders=1000,
            load_setup_per_order_s=3.5,
        )
    else:
        raise ValueError(f"Unknown demand profile: {profile!r}")

    catalog = build_catalog(cal, rng, CONFIG.catalog, demand_cfg)
    gen = generate_demand_and_orders(
        catalog,
        cal,
        rng,
        demand_cfg=demand_cfg,
        truck_cfg=truck_cfg,
        sim_cfg=sim_cfg,
    )
    trucks = build_truck_schedule(history_days + 3, rng, truck_cfg=truck_cfg)

    eval_start_day = gen.window_start_day + sim_cfg.training_days + sim_cfg.warmup_days
    eval_start_date = gen.start_date + pd.Timedelta(days=eval_start_day)
    slot_assignment = abc_slotting(
        catalog, slots, gen.daily_demand, as_of=eval_start_date
    )

    return {
        "profile": profile,
        "slots": slots,
        "catalog": catalog,
        "orders": gen.orders,
        "order_lines": gen.order_lines,
        "receipts": gen.receipts,
        "trucks": trucks,
        "window_start_day": int(gen.window_start_day),
        "slot_assignment": slot_assignment,
        "truck_cfg": truck_cfg,
        "sim_cfg": sim_cfg,
        # Real B2C fulfillment pools small 1-4 line orders into waves so pickers
        # batch multiple orders per cart instead of walking out for a single item.
        "wave_schedule_h": (6.0, 10.0, 14.0, 18.0) if profile == "B2C_ecommerce" else None,
    }


def _profile_worker(task: dict[str, Any]) -> dict[str, Any]:
    data = task["data"]
    sim_cfg: SimulationConfig = data["sim_cfg"]
    truck_cfg: TruckConfig = data["truck_cfg"]
    picking_cfg = CONFIG.picking

    policies = Policies(
        slot_assignment=data["slot_assignment"],
        name=f"{data['profile']}__{task['policy']}",
        wave_schedule_h=data["wave_schedule_h"],
        **task["policy_kw"],
    )
    streams = StochasticStreams.build(
        (sim_cfg.window_days + 2) * 86400.0,
        picking_cfg.n_pickers,
        sim_cfg.seed + 1337 + int(task["replication"]) * CONFIG.experiment.replication_seed_offset,
        picking_cfg,
    )
    res = run_simulation(
        slots=data["slots"],
        catalog=data["catalog"],
        orders=data["orders"],
        order_lines=data["order_lines"],
        receipts=data["receipts"],
        truck_schedule=data["trucks"],
        policies=policies,
        streams=streams,
        window_start_day=int(data["window_start_day"]),
        sim_cfg=sim_cfg,
        picking_cfg=picking_cfg,
        truck_cfg=truck_cfg,
    )
    return {
        "profile": data["profile"],
        "policy": task["policy"],
        "replication": int(task["replication"]),
        **res.kpis,
    }


def summarise_b2c_vs_b2b(raw: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "on_time_rate",
        "distance_per_line_m",
        "mean_orders_per_tour",
        "picker_utilisation",
    ]
    avail = [c for c in cols if c in raw.columns]
    summary = raw.groupby(["profile", "policy"], sort=False)[avail].mean().reset_index()

    delta_ot: list[float] = []
    delta_dist_pct: list[float] = []
    for _, row in summary.iterrows():
        prof_base = summary[
            (summary["profile"] == row["profile"]) & (summary["policy"] == "baseline")
        ]
        if prof_base.empty:
            delta_ot.append(0.0)
            delta_dist_pct.append(0.0)
            continue
        base_ot = float(prof_base["on_time_rate"].iloc[0])
        base_dist = float(prof_base["distance_per_line_m"].iloc[0])
        delta_ot.append(float(row["on_time_rate"]) - base_ot)
        delta_dist_pct.append(
            100.0 * (float(row["distance_per_line_m"]) - base_dist) / max(base_dist, 1e-9)
        )

    summary["delta_on_time_vs_baseline"] = delta_ot
    summary["delta_dist_pct_vs_baseline"] = delta_dist_pct
    return summary


def run_b2c_vs_b2b_study(
    n_replications: int = 3,
    max_workers: int = 1,
    *,
    fast: bool = False,
) -> pd.DataFrame:
    sim_cfg = dataclasses.replace(
        CONFIG.simulation,
        training_days=7,
        warmup_days=2,
        evaluation_days=5 if fast else 14,
    )
    base_cal = load_calibration()
    slots = build_slots(CONFIG.warehouse)

    profile_datasets = {
        "B2B_wholesale": _build_profile_dataset(
            "B2B_wholesale",
            base_cal=base_cal,
            slots=slots,
            sim_cfg=sim_cfg,
            fast=fast,
            seed=202601,
        ),
        "B2C_ecommerce": _build_profile_dataset(
            "B2C_ecommerce",
            base_cal=base_cal,
            slots=slots,
            sim_cfg=sim_cfg,
            fast=fast,
            seed=202602,
        ),
    }

    tasks: list[dict[str, Any]] = []
    for profile, data in profile_datasets.items():
        for policy, policy_kw in PROFILE_POLICIES.items():
            for rep in range(n_replications):
                tasks.append(
                    {
                        "data": data,
                        "policy": policy,
                        "policy_kw": dict(policy_kw),
                        "replication": rep,
                    }
                )

    print(
        f"  [Study B] Dispatching {len(tasks)} runs across "
        f"{min(max_workers, len(tasks))} worker(s)...",
        flush=True,
    )
    rows = run_tasks(_profile_worker, tasks, max_workers=max_workers)
    raw = pd.DataFrame(rows)
    summary = summarise_b2c_vs_b2b(raw)
    for _, r in summary.iterrows():
        print(
            f"    {r['profile']:<15} {r['policy']:<18} "
            f"on_time={r['on_time_rate']:.4f}  "
            f"dist/line={r['distance_per_line_m']:.2f} m  "
            f"orders/tour={r['mean_orders_per_tour']:.2f}  "
            f"util={r['picker_utilisation']:.3f}",
            flush=True,
        )
    return summary


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Phase 6 bottleneck remediation and B2C vs B2B demand profile studies."
    )
    parser.add_argument("--reps", type=int, default=3, help="Replications per scenario/policy")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes")
    parser.add_argument("--fast", action="store_true", help="Run shorter fast horizon")
    args = parser.parse_args(argv)

    pd.set_option("display.width", 220)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print(
        f"\nRunning Phase 6 bottleneck & B2C/B2B studies ({args.reps} replications, "
        f"{args.workers} worker(s){', fast' if args.fast else ''})...\n",
        flush=True,
    )

    context = load_or_build_context()
    study_a = run_bottleneck_remediation_study(
        context, n_replications=args.reps, max_workers=args.workers, fast=args.fast
    )
    study_b = run_b2c_vs_b2b_study(
        n_replications=args.reps, max_workers=args.workers, fast=args.fast
    )

    print("\n" + "=" * 110)
    print("STUDY A: BOTTLENECK REMEDIATION SUMMARY")
    print("=" * 110)
    print(study_a.round(4).to_string(index=False))

    print("\n" + "=" * 110)
    print("STUDY B: B2C E-COMMERCE VS B2B WHOLESALE SUMMARY")
    print("=" * 110)
    print(study_b.round(4).to_string(index=False))

    out_a = REPORTS_DIR / "bottleneck_remediation.csv"
    out_b = REPORTS_DIR / "b2c_vs_b2b_study.csv"
    study_a.round(6).to_csv(out_a, index=False)
    study_b.round(6).to_csv(out_b, index=False)
    print(f"\nReports written to {out_a} and {out_b}")


if __name__ == "__main__":
    main()
