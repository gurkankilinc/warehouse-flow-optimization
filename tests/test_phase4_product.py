"""Unit tests for Phase 4: What-If backend, ROI calculator, 3D replay UI, i18n, CLI, and parallel runner."""

from __future__ import annotations

import ast
import dataclasses
import py_compile
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app import i18n
from app.whatif import build_dashboard_replay_html, compute_roi, run_whatif_comparison
from config import CONFIG
from src.calibration.fit_parameters import fallback_params
from src.cli import COMMANDS, build_parser
from src.experiments._parallel import run_tasks
from src.policies.slotting import abc_slotting
from src.replay.export import GEOMETRY_NOTE
from src.simulation.catalog import build_catalog
from src.simulation.orders import generate_demand_and_orders
from src.simulation.trucks import build_truck_schedule
from src.simulation.warehouse import build_slots

ROOT = Path(__file__).resolve().parents[1]


def _square(x: int) -> int:
    return x * x


def test_compute_roi_calculations():
    roi = compute_roi(
        orders_per_day=200.0,
        baseline_on_time=0.86,
        optimized_on_time=0.98,
        late_penalty_per_order=25.0,
        picker_hourly_cost=20.0,
        shift_hours=17.0,
        working_days_per_year=300,
        n_pickers_baseline=4,
        n_pickers_custom=4,
        n_load_teams_baseline=2,
        n_load_teams_custom=2,
        capacity_gain_pct=43.0,
    )
    assert roi["annual_orders"] == pytest.approx(60_000.0)
    assert roi["annual_misses_avoided"] == pytest.approx(7_200.0)
    assert roi["annual_sla_savings"] == pytest.approx(180_000.0)
    assert roi["annual_labor_cost_delta"] == pytest.approx(0.0)
    assert roi["net_annual_value"] == pytest.approx(180_000.0)
    assert roi["equivalent_pickers_saved"] == pytest.approx(1.72)
    assert roi["capacity_avoided_labor_value"] > 0.0


def test_run_whatif_comparison_fast_slice():
    wh = dataclasses.replace(CONFIG.warehouse, n_aisles=4, bays_per_aisle=6, levels=2, cold_zone_aisles=(0,))
    cat_cfg = dataclasses.replace(CONFIG.catalog, n_skus=40)
    dem_cfg = dataclasses.replace(CONFIG.demand, history_days=20, base_orders_per_day=24.0)
    sim_cfg = dataclasses.replace(CONFIG.simulation, training_days=4, warmup_days=2, evaluation_days=2)
    pick_cfg = dataclasses.replace(CONFIG.picking, n_pickers=2, n_putaway_workers=1)

    rng = np.random.default_rng(12)
    cal = fallback_params()
    slots = build_slots(wh)
    catalog = build_catalog(cal, rng, cat_cfg, dem_cfg)
    gen = generate_demand_and_orders(catalog, cal, rng, demand_cfg=dem_cfg, sim_cfg=sim_cfg)
    trucks = build_truck_schedule(dem_cfg.history_days + 3, rng)
    assign = abc_slotting(catalog, slots, gen.daily_demand)

    tables = {
        "_meta": pd.DataFrame([{"window_start_day": gen.window_start_day}]),
        "warehouse_slots": slots,
        "sku_catalog": catalog,
        "orders": gen.orders,
        "order_lines": gen.order_lines,
        "putaway_receipts": gen.receipts,
        "trucks": trucks,
    }
    ctx = dataclasses.make_dataclass(
        "MiniCtx",
        ["abc_assignment", "urgency_assignment", "forecast_visits", "urgency_share"],
    )(
        abc_assignment=assign,
        urgency_assignment=assign,
        forecast_visits=pd.Series(1.0, index=catalog["sku_id"]),
        urgency_share=pd.Series(0.2, index=catalog["sku_id"]),
    )

    out = run_whatif_comparison(
        tables,
        ctx,
        n_pickers=3,
        n_load_teams=2,
        slotting="affinity_0.5",
        cross_train_loading=True,
        eval_days=2,
        warehouse_cfg=wh,
        base_sim_cfg=sim_cfg,
        picking_cfg=pick_cfg,
    )
    assert out["eval_days"] == 2
    assert 0.0 <= out["baseline"]["on_time_rate"] <= 1.0
    assert 0.0 <= out["custom"]["on_time_rate"] <= 1.0
    assert out["custom"]["distance_per_line_m"] > 0.0


def test_build_dashboard_replay_html_fixture():
    html_str, bundle = build_dashboard_replay_html("fixture")
    assert GEOMETRY_NOTE in html_str
    assert not re.search(r"<script[^>]+src=", html_str, re.IGNORECASE)
    assert bundle["kpis"]["pick_tasks"] == 18


def test_dashboard_i18n_keys_complete_in_tr_and_en():
    src = (ROOT / "app" / "dashboard.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    keys: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "t"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            keys.add(node.args[0].value)

    assert keys
    missing = [k for k in sorted(keys) if k not in i18n.STRINGS]
    assert missing == [], f"Missing i18n keys: {missing}"
    for k in sorted(keys):
        assert i18n.STRINGS[k].get("tr"), f"Empty Turkish string for {k}"
        assert i18n.STRINGS[k].get("en"), f"Empty English string for {k}"


def test_dashboard_compiles_cleanly():
    py_compile.compile(str(ROOT / "app" / "dashboard.py"), doraise=True)


def test_cli_parser_and_subcommands():
    parser = build_parser()
    for cmd in COMMANDS:
        ns, _ = parser.parse_known_args([cmd])
        assert ns.command == cmd


def test_parallel_run_tasks_matches_sequential():
    items = [1, 2, 3, 4, 5]
    seq = run_tasks(_square, items, max_workers=1)
    par = run_tasks(_square, items, max_workers=2)
    assert seq == [1, 4, 9, 16, 25]
    assert par == seq
