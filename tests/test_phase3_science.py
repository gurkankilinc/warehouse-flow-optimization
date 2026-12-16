"""Unit tests for Phase 3 scientific studies: cross-training, affinity slotting, horizon backtest, and ML-3 calibration."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from config import CONFIG, ModelConfig
from src.calibration.fit_parameters import fallback_params
from src.models.demand_forecast import evaluate_slotting_horizon
from src.models.sla_risk import EXTENDED_FEATURES, FEATURES, SLARiskModel
from src.policies.slotting import abc_slotting, affinity_slotting, build_cooccurrence
from src.replay.contract import validate_events, validate_layout
from src.replay.events import EventLogger
from src.replay.layout import build_layout
from src.simulation.catalog import build_catalog
from src.simulation.engine import Policies, StochasticStreams, _risk_features, run_simulation
from src.simulation.orders import generate_demand_and_orders
from src.simulation.trucks import build_truck_schedule
from src.simulation.warehouse import build_slots

SMALL_WAREHOUSE = dataclasses.replace(
    CONFIG.warehouse, n_aisles=4, bays_per_aisle=6, levels=2, cold_zone_aisles=(0,)
)
SMALL_CATALOG = dataclasses.replace(CONFIG.catalog, n_skus=40)
SMALL_DEMAND = dataclasses.replace(CONFIG.demand, history_days=40, base_orders_per_day=24.0)
SMALL_SIM = dataclasses.replace(CONFIG.simulation, training_days=5, warmup_days=1, evaluation_days=5)
SMALL_PICKING = dataclasses.replace(CONFIG.picking, n_pickers=2, n_putaway_workers=1)


def _small_world(seed: int = 19):
    rng = np.random.default_rng(seed)
    cal = fallback_params()
    slots = build_slots(SMALL_WAREHOUSE)
    catalog = build_catalog(cal, rng, SMALL_CATALOG, SMALL_DEMAND)
    gen = generate_demand_and_orders(catalog, cal, rng, demand_cfg=SMALL_DEMAND, sim_cfg=SMALL_SIM)
    trucks = build_truck_schedule(SMALL_DEMAND.history_days + 3, rng)
    assign = abc_slotting(catalog, slots, gen.daily_demand)
    return slots, catalog, gen, trucks, assign


def test_cross_train_false_matches_baseline_and_true_honours_contract():
    slots, catalog, gen, trucks, assign = _small_world()
    horizon_s = (SMALL_SIM.window_days + 2) * 86400.0
    common = dict(
        slots=slots,
        catalog=catalog,
        orders=gen.orders,
        order_lines=gen.order_lines,
        receipts=gen.receipts,
        truck_schedule=trucks,
        window_start_day=gen.window_start_day,
        sim_cfg=SMALL_SIM,
        picking_cfg=SMALL_PICKING,
        warehouse_cfg=SMALL_WAREHOUSE,
        truck_cfg=dataclasses.replace(CONFIG.truck, n_load_teams=1),
    )

    r_off = run_simulation(
        **common,
        policies=Policies(slot_assignment=assign, dispatch="triage", loading="triage", cross_train_loading=False),
        streams=StochasticStreams.build(horizon_s, SMALL_PICKING.n_pickers, 55, SMALL_PICKING),
    )
    assert "cross_train_helps" not in r_off.kpis

    logger = EventLogger()
    r_on = run_simulation(
        **common,
        policies=Policies(slot_assignment=assign, dispatch="triage", loading="triage", cross_train_loading=True),
        streams=StochasticStreams.build(horizon_s, SMALL_PICKING.n_pickers, 55, SMALL_PICKING),
        event_log=logger,
    )
    assert "cross_train_helps" in r_on.kpis
    assert "cross_train_picker_h" in r_on.kpis

    layout = build_layout(slots, SMALL_WAREHOUSE, dataclasses.replace(CONFIG.truck, n_load_teams=1))
    assert validate_layout(layout) == []
    assert validate_events(logger.to_dataframe(), layout) == []


def test_affinity_slotting_constraints_clustering_and_no_leakage():
    slots, catalog, gen, _, _ = _small_world(seed=23)
    origin_h = gen.window_start_day * 24.0
    train_end_s = float(SMALL_SIM.training_end_s)

    cooc_base = build_cooccurrence(gen.orders, gen.order_lines, origin_h=origin_h, training_end_s=train_end_s)

    # Leakage test: modifying order lines after training_end_s must not alter co-occurrence.
    created_s = (gen.orders["created_h"] - origin_h) * 3600.0
    eval_orders = set(gen.orders.loc[created_s >= train_end_s, "order_id"])
    assert eval_orders
    tampered_lines = gen.order_lines.copy()
    tampered_lines.loc[tampered_lines["order_id"].isin(eval_orders), "sku_id"] = "SKU0001"
    cooc_after = build_cooccurrence(gen.orders, tampered_lines, origin_h=origin_h, training_end_s=train_end_s)
    assert cooc_base == cooc_after

    scores = np.linspace(100.0, 1.0, len(catalog))
    assigned = affinity_slotting(catalog, slots, scores, cooc_base, alpha=0.5)
    assert len(assigned) == len(catalog)
    assert assigned["slot_id"].nunique() == len(catalog)

    merged = (
        assigned.merge(catalog, on="sku_id")
        .merge(slots[["slot_id", "aisle", "is_cold", "is_ground"]], on="slot_id", suffixes=("_sku", "_slot"))
    )
    assert (merged["is_cold_sku"] == merged["is_cold_slot"]).all()
    assert (~merged["is_heavy"] | merged["is_ground"]).all()

    # Synthetic clustering check: two ambient SKUs with huge co-occurrence must land in the same aisle.
    amb = catalog[~catalog["is_cold"] & ~catalog["is_heavy"]]["sku_id"].tolist()[:2]
    if len(amb) == 2:
        synth_cooc = {amb[0]: {amb[1]: 5000.0}, amb[1]: {amb[0]: 5000.0}}
        synth_scores = np.ones(len(catalog))
        synth_scores[catalog["sku_id"] == amb[0]] = 100.0
        synth_scores[catalog["sku_id"] == amb[1]] = 2.0
        res = affinity_slotting(catalog, slots, synth_scores, synth_cooc, alpha=0.8)
        aisles = res.merge(slots[["slot_id", "aisle"]], on="slot_id").set_index("sku_id")["aisle"]
        assert aisles[amb[0]] == aisles[amb[1]]


def test_evaluate_slotting_horizon_returns_valid_metrics():
    dates = pd.date_range("2023-01-02", periods=90, freq="D")
    skus = [f"S{i:03d}" for i in range(10)]
    rng = np.random.default_rng(1)
    daily = pd.DataFrame(
        [
            {"date": d, "sku_id": s, "demand": int(rng.poisson(1 + (9 - i) * 2))}
            for i, s in enumerate(skus)
            for d in dates
        ]
    )
    catalog = pd.DataFrame(
        {
            "sku_id": skus,
            "category": ["Electronics"] * 10,
            "is_cold": [False] * 10,
            "is_heavy": [False] * 10,
            "volume_l": [1.0] * 10,
            "weight_kg": [1.0] * 10,
        }
    )
    cutoff = pd.Timestamp("2023-03-20")
    cfg = ModelConfig(n_estimators=15, min_samples_leaf=5, early_stopping_rounds=5, seed=42)
    report = evaluate_slotting_horizon(daily, catalog, cutoff, horizon_days=14, model_cfg=cfg)
    assert set(report["estimator"]) == {"lightgbm_frozen", "trailing_28d", "trailing_56d", "trailing_90d"}
    assert (report["wmape"] >= 0).all()
    assert report["spearman_rho"].between(-1.0, 1.0).all()


def test_sla_risk_calibration_and_extended_features():
    rng = np.random.default_rng(9)
    n = 300
    df = pd.DataFrame({c: rng.normal(size=n) for c in EXTENDED_FEATURES})
    df["slack_s"] = rng.uniform(-1000, 3000, size=n)
    df["staging_fill_ratio"] = rng.uniform(0, 1, size=n)
    df["missed"] = ((df["slack_s"] < 500) & (rng.random(n) > 0.25)).astype(int)

    train = df.iloc[:200]
    valid = df.iloc[200:250]
    test = df.iloc[250:]
    cfg = ModelConfig(n_estimators=20, min_samples_leaf=5, early_stopping_rounds=5, seed=42)

    for cal in (None, "isotonic", "sigmoid"):
        m_ext = SLARiskModel().fit(train, valid, cfg, calibrate=cal, use_extended_features=True)
        assert m_ext.features == EXTENDED_FEATURES
        p = m_ext.predict_proba(test)
        assert p.shape == (len(test),)
        assert np.all((p >= 0.0) & (p <= 1.0))

    # Legacy 9-feature model still predicts cleanly on enriched frame.
    m_leg = SLARiskModel().fit(train, valid, cfg)
    assert m_leg.features == FEATURES
    p_leg = m_leg.predict_proba(test)
    assert np.all((p_leg >= 0.0) & (p_leg <= 1.0))

    # Verify _risk_features emits all EXTENDED_FEATURES.
    slots, catalog, gen, trucks, assign = _small_world(seed=31)
    res = run_simulation(
        slots=slots,
        catalog=catalog,
        orders=gen.orders,
        order_lines=gen.order_lines,
        receipts=gen.receipts,
        truck_schedule=trucks,
        policies=Policies(slot_assignment=assign),
        streams=StochasticStreams.build((SMALL_SIM.window_days + 2) * 86400.0, SMALL_PICKING.n_pickers, 7, SMALL_PICKING),
        window_start_day=gen.window_start_day,
        log_risk_snapshots=True,
        sim_cfg=SMALL_SIM,
        picking_cfg=SMALL_PICKING,
        warehouse_cfg=SMALL_WAREHOUSE,
    )
    assert set(EXTENDED_FEATURES) <= set(res.risk_snapshots.columns)
