"""Unit tests for experiment statistics, policy exports, and model determinism."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from config import ModelConfig
from src.experiments.run_comparison import paired_deltas
from src.experiments.stress_test import summarise as summarise_stress
from src.features.build import build_demand_features
from src.models.demand_forecast import DemandForecaster
from src.policies import dispatch as dispatch_mod


def test_paired_deltas_uses_student_t_critical_value():
    raw = pd.DataFrame(
        [
            {"replication": r, "scenario": "baseline", "on_time_rate": 0.80}
            for r in range(5)
        ]
        + [
            {"replication": r, "scenario": "optimized", "on_time_rate": 0.80 + val}
            for r, val in enumerate([0.08, 0.10, 0.12, 0.14, 0.16])
        ]
    )

    out = paired_deltas(raw, kpi="on_time_rate")
    row = out.iloc[0]

    deltas = np.array([0.08, 0.10, 0.12, 0.14, 0.16])
    sem = deltas.std(ddof=1) / np.sqrt(5)
    t_crit = float(stats.t.ppf(0.975, df=4))

    assert row["delta_mean"] == pytest.approx(deltas.mean())
    assert row["delta_ci95_low"] == pytest.approx(deltas.mean() - t_crit * sem)
    assert row["delta_ci95_high"] == pytest.approx(deltas.mean() + t_crit * sem)


def test_paired_deltas_handles_single_replication():
    raw = pd.DataFrame(
        [
            {"replication": 0, "scenario": "baseline", "on_time_rate": 0.85},
            {"replication": 0, "scenario": "optimized", "on_time_rate": 0.95},
        ]
    )
    out = paired_deltas(raw, kpi="on_time_rate")
    row = out.iloc[0]
    assert row["delta_mean"] == pytest.approx(0.10)
    assert row["delta_ci95_low"] == pytest.approx(0.10)
    assert row["delta_ci95_high"] == pytest.approx(0.10)


def test_stress_summarise_uses_student_t_critical_value():
    deltas = np.array([0.01, 0.02, 0.03, 0.04, 0.05])
    rows = []
    for r, d in enumerate(deltas):
        rows.append({"condition": "normal", "scenario": "baseline", "replication": r, "on_time_rate": 0.80})
        rows.append({"condition": "normal", "scenario": "optimized", "replication": r, "on_time_rate": 0.80 + d})

    out = summarise_stress(pd.DataFrame(rows), kpi="on_time_rate")
    row = out.iloc[0]

    sem = deltas.std(ddof=1) / np.sqrt(5)
    t_crit = float(stats.t.ppf(0.975, df=4))
    assert row["ci95_low"] == pytest.approx(deltas.mean() - t_crit * sem)
    assert row["ci95_high"] == pytest.approx(deltas.mean() + t_crit * sem)
    assert bool(row["holds_up"]) is True


def test_stress_summarise_handles_single_replication():
    raw = pd.DataFrame(
        [
            {"condition": "normal", "scenario": "baseline", "replication": 0, "on_time_rate": 0.80},
            {"condition": "normal", "scenario": "optimized", "replication": 0, "on_time_rate": 0.90},
        ]
    )
    out = summarise_stress(raw, kpi="on_time_rate")
    row = out.iloc[0]
    assert row["delta"] == pytest.approx(0.10)
    assert row["ci95_low"] == pytest.approx(0.10)
    assert row["ci95_high"] == pytest.approx(0.10)
    assert bool(row["holds_up"]) is True


def test_dispatch_triage_is_exported():
    assert "dispatch_triage" in dispatch_mod.__all__
    assert hasattr(dispatch_mod, "dispatch_triage")


def test_demand_forecaster_is_deterministic():
    dates = pd.date_range("2023-01-02", periods=90, freq="D")
    skus = ["S001", "S002", "S003"]
    rng = np.random.default_rng(123)
    daily = pd.DataFrame(
        [
            {"date": d, "sku_id": s, "demand": int(rng.poisson(4 + i))}
            for i, s in enumerate(skus)
            for d in dates
        ]
    )
    catalog = pd.DataFrame(
        {
            "sku_id": skus,
            "category": ["Electronics", "Food", "Apparel"],
            "is_cold": [False, True, False],
            "is_heavy": [False, False, True],
            "volume_l": [1.0, 2.0, 3.0],
            "weight_kg": [1.0, 2.0, 3.0],
        }
    )
    cfg = ModelConfig(n_estimators=20, min_samples_leaf=5, early_stopping_rounds=5, seed=42)
    feats = build_demand_features(daily, catalog, cfg).dropna(subset=["lag_28"]).reset_index(drop=True)
    cut = feats["date"].max() - pd.Timedelta(days=7)
    train = feats[feats["date"] < cut]
    valid = feats[feats["date"] >= cut]

    m1 = DemandForecaster().fit(train, valid, cfg)
    m2 = DemandForecaster().fit(train, valid, cfg)

    np.testing.assert_array_equal(m1.predict(valid), m2.predict(valid))
