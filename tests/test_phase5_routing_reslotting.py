"""Tests for Phase 5B routing enhancements and constrained rolling re-slotting."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.experiments.routing_reslotting_study import (
    run_reslotting_study,
    run_routing_benchmark,
)
from src.policies.reslotting import (
    compute_relocation_moves,
    constrained_reslotting,
    evaluate_rolling_reslotting,
)
from src.policies.routing import (
    build_distance_matrix,
    or_opt,
    route_congestion_aware,
    route_nn_2opt,
    route_nn_or_opt,
    route_s_shape,
    two_opt,
)
from src.policies.slotting import assign_slots, assignment_cost
from src.utils.geometry import tour_length, travel_distance
from tests.test_optimization import make_catalog, make_slots


def _random_stops(rng: np.random.Generator, n: int, n_aisles: int = 8):
    x = rng.choice(np.arange(n_aisles) * 3.0, n)
    y = rng.uniform(4.0, 30.0, n)
    return x, y


# ----------------------------------------------------------------------
# Or-opt & routing policies
# ----------------------------------------------------------------------


@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_or_opt_handles_small_tours(n):
    rng = np.random.default_rng(100 + n)
    x, y = _random_stops(rng, n)
    dist = build_distance_matrix(x, y, cross_aisle_ys=(0.0, 16.4, 32.8))
    seq = np.arange(1, n + 1, dtype=int)
    out = or_opt(seq, dist)
    assert sorted(out.tolist()) == list(range(1, n + 1))
    assert tour_length(out, dist) <= tour_length(seq, dist) + 1e-9


def test_or_opt_never_lengthens_tour():
    rng = np.random.default_rng(202)
    cross = (0.0, 16.4, 32.8)
    for _ in range(40):
        n = int(rng.integers(3, 25))
        x, y = _random_stops(rng, n)
        dist = build_distance_matrix(x, y, cross_aisle_ys=cross)
        initial = rng.permutation(np.arange(1, n + 1))
        improved = or_opt(initial, dist)
        assert sorted(improved.tolist()) == list(range(1, n + 1))
        assert tour_length(improved, dist) <= tour_length(initial, dist) + 1e-9


def test_or_opt_improves_2opt_local_optimum_when_relocation_helps():
    # Craft an asymmetric distance matrix where 2-opt finds no improving reversal
    # but relocating a single stop strictly shortens the tour.
    dist = np.array(
        [
            [0.0, 1.0, 10.0, 10.0, 10.0],
            [10.0, 0.0, 1.0, 10.0, 10.0],
            [10.0, 10.0, 0.0, 1.0, 10.0],
            [1.0, 10.0, 10.0, 0.0, 10.0],
            [10.0, 1.0, 10.0, 10.0, 0.0],
        ]
    )
    # Sequence [1, 2, 4, 3]: 0->1(1) + 1->2(1) + 2->4(10) + 4->3(10) + 3->0(1) = 23
    # Move stop 4 to front -> [4, 1, 2, 3]: 0->4(10) + 4->1(1) + 1->2(1) + 2->3(1) + 3->0(1) = 14
    seq = np.array([1, 2, 4, 3], dtype=int)
    out = or_opt(seq, dist)
    assert tour_length(out, dist) < tour_length(seq, dist) - 1e-9
    assert tour_length(out, dist) == pytest.approx(14.0)


@pytest.mark.parametrize("router", [route_nn_or_opt, route_congestion_aware])
@pytest.mark.parametrize("n", [0, 1, 2])
def test_new_routers_handle_degenerate_tours(router, n):
    x = np.array([3.0] * n)
    y = np.linspace(5.0, 9.0, n) if n else np.array([])
    order, distance = router(x, y)
    assert len(order) == n
    assert sorted(order.tolist()) == list(range(n))
    assert distance >= 0.0


def test_nn_or_opt_matches_or_beats_nn_2opt_and_s_shape():
    rng = np.random.default_rng(303)
    cross = (0.0, 16.4, 32.8)
    s_dists, two_dists, or_dists = [], [], []
    for _ in range(50):
        x, y = _random_stops(rng, int(rng.integers(8, 30)))
        _, ds = route_s_shape(x, y, 0.0, cross)
        _, d2 = route_nn_2opt(x, y, 0.0, cross)
        order_or, dor = route_nn_or_opt(x, y, 0.0, cross)
        assert sorted(order_or.tolist()) == list(range(len(x)))
        dist = build_distance_matrix(x, y, 0.0, cross)
        assert dor == pytest.approx(tour_length(order_or + 1, dist))
        s_dists.append(ds)
        two_dists.append(d2)
        or_dists.append(dor)

    assert np.mean(or_dists) <= np.mean(two_dists) + 1e-9
    assert np.mean(or_dists) < np.mean(s_dists)


def test_nn_or_opt_single_cross_aisle_ties_s_shape():
    rng = np.random.default_rng(404)
    for _ in range(20):
        x, y = _random_stops(rng, int(rng.integers(6, 25)))
        _, ds = route_s_shape(x, y, 0.0, (0.0,))
        _, dor = route_nn_or_opt(x, y, 0.0, (0.0,))
        assert dor == pytest.approx(ds, rel=1e-9)


def test_congestion_aware_delegates_when_none_and_reports_physical_distance():
    rng = np.random.default_rng(505)
    cross = (0.0, 16.4, 32.8)
    x, y = _random_stops(rng, 18)

    o_none, d_none = route_congestion_aware(x, y, 0.0, cross, aisle_congestion=None)
    o_2opt, d_2opt = route_nn_2opt(x, y, 0.0, cross)
    assert np.array_equal(o_none, o_2opt)
    assert d_none == pytest.approx(d_2opt)

    cong_map = {round(float(ax), 3): 1.0 + 0.25 * (i % 2) for i, ax in enumerate(np.unique(x))}
    o_map, d_map = route_congestion_aware(x, y, 0.0, cross, aisle_congestion=cong_map)
    assert sorted(o_map.tolist()) == list(range(len(x)))
    dist = build_distance_matrix(x, y, 0.0, cross)
    assert d_map == pytest.approx(tour_length(o_map + 1, dist))

    # Array-like input & clipping below 1.0
    mult_arr = np.full(len(x), 0.5)
    o_arr, d_arr = route_congestion_aware(x, y, 0.0, cross, aisle_congestion=mult_arr)
    o_or, d_or = route_nn_or_opt(x, y, 0.0, cross)
    assert np.array_equal(o_arr, o_or)
    assert d_arr == pytest.approx(d_or)

    with pytest.raises(ValueError):
        route_congestion_aware(x, y, 0.0, cross, aisle_congestion=np.ones(len(x) + 1))


def test_congestion_aware_penalizes_congested_aisle():
    # Two symmetric choices from dock (0, 0): aisle 3.0 vs aisle 6.0.
    # Make aisle 3.0 heavily congested via sparse dict; nearest-neighbor from dock
    # would pick 3.0 first without congestion, whereas congestion-aware avoids it first.
    x = np.array([3.0, 6.0])
    y = np.array([10.0, 10.0])
    cross = (0.0, 20.0)
    order, phys_dist = route_congestion_aware(x, y, 0.0, cross, aisle_congestion={3.0: 5.0})
    dist = build_distance_matrix(x, y, 0.0, cross)
    assert phys_dist == pytest.approx(tour_length(order + 1, dist))
    assert order[0] == 1  # visits uncongested x=6.0 before congested x=3.0


# ----------------------------------------------------------------------
# Re-slotting
# ----------------------------------------------------------------------


def test_compute_relocation_moves_empty_and_exact_distance():
    slots = make_slots(n_aisles=4, n_bays=5, levels=2, cold_aisles=(0,))
    catalog = make_catalog(12, cold_frac=0.25, heavy_frac=0.25, seed=1)
    scores = np.linspace(1.0, 12.0, len(catalog))
    a1 = assign_slots(catalog, slots, scores)

    empty_moves = compute_relocation_moves(a1, a1, slots)
    assert empty_moves.empty
    assert list(empty_moves.columns) == [
        "sku_id",
        "old_slot_id",
        "new_slot_id",
        "move_distance_m",
        "relocation_time_s",
    ]

    # Swap two SKUs between slots and verify exact travel distance + time
    a2 = a1.copy()
    s0, s1 = a2.loc[0, "slot_id"], a2.loc[1, "slot_id"]
    a2.loc[0, "slot_id"] = s1
    a2.loc[1, "slot_id"] = s0

    cross = (0.0, 12.0)
    moves = compute_relocation_moves(
        a1, a2, slots, setup_s=40.0, handling_s=20.0, walking_speed_mps=1.5, cross_aisle_ys=cross
    )
    assert len(moves) == 2
    c0 = slots.set_index("slot_id").loc[s0]
    c1 = slots.set_index("slot_id").loc[s1]
    expected_d = travel_distance(float(c0["x"]), float(c0["y"]), float(c1["x"]), float(c1["y"]), cross)
    assert moves["move_distance_m"].iloc[0] == pytest.approx(expected_d)
    assert moves["relocation_time_s"].iloc[0] == pytest.approx(40.0 + expected_d / 1.5 + 20.0)


def test_constrained_reslotting_respects_budget_constraints_and_cost():
    slots = make_slots(n_aisles=6, n_bays=6, levels=2, cold_aisles=(0, 1))
    catalog = make_catalog(50, cold_frac=0.3, heavy_frac=0.25, seed=9)
    rng = np.random.default_rng(9)
    old_scores = rng.uniform(1.0, 20.0, len(catalog))
    old_assign = assign_slots(catalog, slots, old_scores)

    # Flip scores strongly so many relocations are beneficial
    new_scores = old_scores[::-1] * 25.0

    # Budget = 0 returns unchanged assignment & empty moves
    zero_assign, zero_moves = constrained_reslotting(old_assign, catalog, slots, new_scores, max_moves=0)
    assert zero_moves.empty
    assert "expected_travel_saved_m" in zero_moves.columns
    assert zero_assign["slot_id"].tolist() == old_assign["slot_id"].tolist()

    # Budget = 10 respects move cap, feasibility, uniqueness, and exact savings accounting
    applied, moves = constrained_reslotting(
        old_assign, catalog, slots, new_scores, max_moves=10, relocation_cost_m_equiv=50.0
    )
    assert 0 < len(moves) <= 10
    assert applied["slot_id"].nunique() == len(catalog)
    merged = applied.merge(catalog, on="sku_id").merge(
        slots[["slot_id", "is_cold", "is_ground"]], on="slot_id", suffixes=("_sku", "_slot")
    )
    assert (merged["is_cold_sku"] == merged["is_cold_slot"]).all()
    assert (~merged["is_heavy"] | merged["is_ground"]).all()

    actual_saved = assignment_cost(old_assign, slots, new_scores) - assignment_cost(
        applied, slots, new_scores
    )
    assert moves["expected_travel_saved_m"].sum() == pytest.approx(actual_saved)
    assert actual_saved > len(moves) * 50.0

    # Prohibitive relocation cost produces 0 moves
    _, no_moves = constrained_reslotting(
        old_assign, catalog, slots, new_scores, max_moves=None, relocation_cost_m_equiv=1e9
    )
    assert no_moves.empty


def test_constrained_reslotting_full_warehouse_uses_two_swaps():
    # Exact 100% occupancy (no vacant slots): only 2-swaps can improve layout.
    slots = make_slots(n_aisles=2, n_bays=4, levels=2, cold_aisles=(0,))
    catalog = make_catalog(len(slots), cold_frac=0.5, heavy_frac=0.25, seed=4)
    old_scores = np.linspace(100.0, 1.0, len(catalog))
    old_assign = assign_slots(catalog, slots, old_scores)

    new_scores = old_scores[::-1] * 20.0
    applied, moves = constrained_reslotting(
        old_assign, catalog, slots, new_scores, max_moves=4, relocation_cost_m_equiv=10.0
    )
    assert len(moves) in (2, 4)
    assert applied["slot_id"].nunique() == len(catalog)
    assert assignment_cost(applied, slots, new_scores) < assignment_cost(old_assign, slots, new_scores)


def test_evaluate_rolling_reslotting_is_leakage_free_and_net_positive():
    slots = make_slots(n_aisles=6, n_bays=6, levels=2, cold_aisles=(0,))
    catalog = make_catalog(40, cold_frac=0.25, heavy_frac=0.2, seed=7)
    dates = pd.date_range("2024-01-01", periods=35, freq="D")

    def _build_demand(spike_last_week: float) -> pd.DataFrame:
        rows = []
        for d_idx, dt in enumerate(dates):
            for s_idx, sku in enumerate(catalog["sku_id"]):
                if d_idx < 14:
                    dem = 30.0 if s_idx < 10 else 1.0
                elif d_idx < 28:
                    dem = 1.0 if s_idx < 10 else (40.0 if s_idx >= 30 else 2.0)
                else:
                    dem = spike_last_week if s_idx == 15 else (40.0 if s_idx >= 30 else 2.0)
                rows.append({"date": dt, "sku_id": sku, "demand": dem})
        return pd.DataFrame(rows)

    dd_base = _build_demand(spike_last_week=2.0)
    dd_future_spike = _build_demand(spike_last_week=5000.0)

    res = evaluate_rolling_reslotting(
        dd_base,
        catalog,
        slots,
        start_day=14,
        eval_days=21,
        period_days=7,
        move_budgets=(0, 10, None),
        relocation_cost_m_equiv=50.0,
    )
    assert len(res) == 3
    static_row = res[res["move_budget"] == 0].iloc[0]
    assert static_row["total_moves"] == 0
    assert static_row["relocation_labor_h"] == pytest.approx(0.0)
    assert static_row["pick_travel_saved_m"] == pytest.approx(0.0)
    assert static_row["net_time_saved_h"] == pytest.approx(0.0)
    assert not bool(static_row["net_positive"])

    unlim_row = res[res["move_budget"].isna()].iloc[0]
    assert unlim_row["total_moves"] > 0
    assert unlim_row["pick_travel_saved_m"] > 0.0
    assert bool(unlim_row["net_positive"])

    # Leakage check: changing demand ONLY in days 28..34 must NOT alter period 0..1
    # moves (test on eval_days=14 covering days 14..27).
    res_p01_base = evaluate_rolling_reslotting(
        dd_base, catalog, slots, start_day=14, eval_days=14, period_days=7, move_budgets=(0, None)
    )
    res_p01_spike = evaluate_rolling_reslotting(
        dd_future_spike, catalog, slots, start_day=14, eval_days=14, period_days=7, move_budgets=(0, None)
    )
    pd.testing.assert_frame_equal(res_p01_base, res_p01_spike)


# ----------------------------------------------------------------------
# Experiment script smoke tests
# ----------------------------------------------------------------------


def test_routing_reslotting_study_functions_and_cli_help():
    routing_df = run_routing_benchmark(n_reps=1, max_workers=1, fast=True)
    assert list(routing_df.columns) == [
        "n_cross_aisles",
        "policy",
        "mean_distance_m",
        "vs_s_shape_pct",
        "n_tours",
    ]
    assert set(routing_df["n_cross_aisles"]) == {1, 2, 3, 4}
    assert set(routing_df["policy"]) == {"s_shape", "nn_2opt", "nn_or_opt", "congestion_aware"}

    reslot_df = run_reslotting_study(fast=True)
    assert not reslot_df.empty
    assert "net_time_saved_h" in reslot_df.columns

    proc = subprocess.run(
        [sys.executable, "-m", "src.experiments.routing_reslotting_study", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--reps" in proc.stdout
    assert "--workers" in proc.stdout
    assert "--fast" in proc.stdout
