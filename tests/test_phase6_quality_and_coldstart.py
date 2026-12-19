"""Phase 6 (v1.0.0) cold-start context and repository quality-gate tests."""

from __future__ import annotations

import ast
import asyncio
import dataclasses
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from app.cold_start import LightweightContext, build_lightweight_context
from app.whatif import build_dashboard_replay_html, run_whatif_comparison
from config import CONFIG
from src.api.app import create_app
from src.calibration.fit_parameters import fallback_params
from src.simulation.catalog import build_catalog
from src.simulation.orders import generate_demand_and_orders
from src.simulation.trucks import build_truck_schedule
from src.simulation.warehouse import build_slots

ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_tables(
    *,
    seed: int = 7,
    n_skus: int = 40,
    history_days: int = 72,
    base_orders_per_day: float = 14.0,
    training_days: int | None = None,
    warmup_days: int | None = None,
    evaluation_days: int = 3,
    include_start_date: bool = True,
) -> tuple[dict[str, pd.DataFrame], Any, Any, Any]:
    t_days = CONFIG.simulation.training_days if training_days is None else training_days
    w_days = CONFIG.simulation.warmup_days if warmup_days is None else warmup_days
    wh_cfg = dataclasses.replace(
        CONFIG.warehouse, n_aisles=4, bays_per_aisle=6, levels=2, cold_zone_aisles=(0,)
    )
    cat_cfg = dataclasses.replace(CONFIG.catalog, n_skus=n_skus)
    dem_cfg = dataclasses.replace(
        CONFIG.demand, history_days=history_days, base_orders_per_day=base_orders_per_day
    )
    sim_cfg = dataclasses.replace(
        CONFIG.simulation,
        training_days=t_days,
        warmup_days=w_days,
        evaluation_days=evaluation_days,
    )
    pick_cfg = dataclasses.replace(CONFIG.picking, n_pickers=2, n_putaway_workers=1)

    rng = np.random.default_rng(seed)
    cal = fallback_params()
    slots = build_slots(wh_cfg)
    catalog = build_catalog(cal, rng, cat_cfg, dem_cfg)
    gen = generate_demand_and_orders(catalog, cal, rng, demand_cfg=dem_cfg, sim_cfg=sim_cfg)
    trucks = build_truck_schedule(
        dem_cfg.history_days + 5, rng, start_date=gen.start_date
    )

    meta_row: dict[str, Any] = {"window_start_day": gen.window_start_day}
    if include_start_date:
        meta_row["start_date"] = gen.start_date.isoformat()

    tables = {
        "_meta": pd.DataFrame([meta_row]),
        "warehouse_slots": slots,
        "sku_catalog": catalog,
        "daily_demand": gen.daily_demand,
        "orders": gen.orders,
        "order_lines": gen.order_lines,
        "putaway_receipts": gen.receipts,
        "trucks": trucks,
    }
    return tables, wh_cfg, sim_cfg, pick_cfg


def _assert_assignment_feasible(
    assignment: pd.DataFrame, catalog: pd.DataFrame, slots: pd.DataFrame
) -> None:
    assert len(assignment) == len(catalog)
    assert assignment["slot_id"].is_unique
    assert assignment["sku_id"].is_unique

    merged = (
        assignment.merge(catalog[["sku_id", "is_cold", "is_heavy"]], on="sku_id", how="left")
        .merge(
            slots[["slot_id", "is_cold", "is_ground"]],
            on="slot_id",
            how="left",
            suffixes=("_sku", "_slot"),
        )
    )
    assert (merged["is_cold_sku"] == merged["is_cold_slot"]).all()
    assert (~merged["is_heavy"] | merged["is_ground"]).all()


async def _asgi_get(asgi_app, path: str) -> tuple[int, dict[str, str], bytes]:
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": [],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }

    async def receive() -> dict[str, Any]:
        return {"type": "http.disconnect"}

    status_code = 500
    headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
            headers.update(
                {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in message.get("headers", [])}
            )
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    await asgi_app(scope, receive, send)
    return status_code, headers, b"".join(chunks)


# ---------------------------------------------------------------------------
# Cold-start tests
# ---------------------------------------------------------------------------


def test_cold_start_does_not_import_streamlit():
    src = (ROOT / "app" / "cold_start.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "streamlit" and not alias.name.startswith("streamlit.")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert mod != "streamlit" and not mod.startswith("streamlit.")


def test_build_lightweight_context_fast_feasible_and_leakage_free():
    tables, _, _, _ = _make_synthetic_tables(include_start_date=True)

    t0 = time.perf_counter()
    ctx = build_lightweight_context(tables)
    elapsed = time.perf_counter() - t0

    assert isinstance(ctx, LightweightContext)
    assert ctx.is_lightweight is True
    assert ctx.pick_time_model is None
    assert ctx.risk_model is None
    assert elapsed < 1.0

    catalog = tables["sku_catalog"]
    slots = tables["warehouse_slots"]
    _assert_assignment_feasible(ctx.abc_assignment, catalog, slots)
    _assert_assignment_feasible(ctx.urgency_assignment, catalog, slots)
    assert list(ctx.forecast_visits.index) == list(catalog["sku_id"])
    assert list(ctx.urgency_share.index) == list(catalog["sku_id"])
    assert (ctx.forecast_visits >= 0.0).all()
    assert ((ctx.urgency_share >= 0.0) & (ctx.urgency_share <= 1.0)).all()

    # Leakage check: heavily perturb everything at or after the training cut-off.
    meta = tables["_meta"].iloc[0]
    start_date = pd.Timestamp(meta["start_date"])
    cutoff_day = int(meta["window_start_day"]) + int(CONFIG.simulation.training_days)
    cutoff_date = start_date + pd.Timedelta(days=cutoff_day)
    cutoff_h = cutoff_day * 24.0

    perturbed_demand = tables["daily_demand"].copy()
    post_mask = pd.to_datetime(perturbed_demand["date"]) >= cutoff_date
    assert post_mask.any()
    perturbed_demand.loc[post_mask, "demand"] = (
        perturbed_demand.loc[post_mask, "demand"] * 100 + 9999
    )

    perturbed_orders = tables["orders"].copy()
    post_order_mask = perturbed_orders["created_h"] >= cutoff_h
    assert post_order_mask.any()
    perturbed_orders.loc[post_order_mask, "service_level"] = np.where(
        perturbed_orders.loc[post_order_mask, "service_level"] == "SAME_DAY",
        "STANDARD",
        "SAME_DAY",
    )

    perturbed_tables = {
        **tables,
        "daily_demand": perturbed_demand,
        "orders": perturbed_orders,
    }
    ctx_perturbed = build_lightweight_context(perturbed_tables)

    pd.testing.assert_frame_equal(ctx.abc_assignment, ctx_perturbed.abc_assignment)
    pd.testing.assert_frame_equal(ctx.urgency_assignment, ctx_perturbed.urgency_assignment)
    pd.testing.assert_series_equal(ctx.forecast_visits, ctx_perturbed.forecast_visits)
    pd.testing.assert_series_equal(ctx.urgency_share, ctx_perturbed.urgency_share)


def test_build_lightweight_context_fallback_start_date_and_empty_training_orders():
    tables, _, _, _ = _make_synthetic_tables(include_start_date=False)
    tables_empty_orders = {
        **tables,
        "orders": tables["orders"].iloc[0:0].copy(),
        "order_lines": tables["order_lines"].iloc[0:0].copy(),
    }
    ctx = build_lightweight_context(tables_empty_orders)
    assert ctx.is_lightweight is True
    assert (ctx.urgency_share == 0.0).all()
    _assert_assignment_feasible(
        ctx.urgency_assignment, tables["sku_catalog"], tables["warehouse_slots"]
    )


def test_lightweight_context_works_with_whatif_and_live_replay():
    tables, wh_cfg, sim_cfg, pick_cfg = _make_synthetic_tables(
        history_days=72,
        base_orders_per_day=12.0,
        training_days=CONFIG.simulation.training_days,
        warmup_days=CONFIG.simulation.warmup_days,
        evaluation_days=2,
    )
    ctx = build_lightweight_context(tables)

    comp = run_whatif_comparison(
        tables,
        ctx,
        n_pickers=2,
        n_load_teams=2,
        eval_days=2,
        warehouse_cfg=wh_cfg,
        base_sim_cfg=sim_cfg,
        picking_cfg=pick_cfg,
    )
    assert comp["eval_days"] == 2
    assert 0.0 <= comp["baseline"]["on_time_rate"] <= 1.0
    assert 0.0 <= comp["custom"]["on_time_rate"] <= 1.0

    replay_tables = {
        **tables,
        "warehouse_slots": build_slots(CONFIG.warehouse),
    }
    replay_ctx = build_lightweight_context(replay_tables)
    html_str, bundle = build_dashboard_replay_html(
        "live", tables=replay_tables, context=replay_ctx, scenario="optimized", days=1
    )
    assert "<!doctype html>" in html_str.lower() or "<html" in html_str.lower()
    assert bundle["meta"]["scenario"] == "optimized"


# ---------------------------------------------------------------------------
# Repository code & contract quality gates (v1.0.0)
# ---------------------------------------------------------------------------


def _iter_python_files(*rel_paths: str) -> list[Path]:
    files: list[Path] = []
    for rel in rel_paths:
        target = ROOT / rel
        if target.is_file() and target.suffix == ".py":
            files.append(target)
        elif target.is_dir():
            files.extend(
                p for p in sorted(target.rglob("*.py")) if "__pycache__" not in p.parts
            )
    return files


def test_all_python_files_parse_without_conflict_markers():
    py_files = _iter_python_files("config.py", "src", "app", "tests")
    assert py_files
    left_marker = "<" * 7 + " "
    right_marker = ">" * 7 + " "
    for path in py_files:
        text = path.read_text(encoding="utf-8")
        assert left_marker not in text, f"Conflict marker in {path}"
        assert right_marker not in text, f"Conflict marker in {path}"
        ast.parse(text, filename=str(path))


def test_all_dunder_all_exports_exist():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    py_files = _iter_python_files("src", "app")
    assert py_files
    for path in py_files:
        rel = path.relative_to(ROOT)
        if rel == Path("app") / "dashboard.py":
            # app/dashboard.py runs st.set_page_config() at module top level.
            continue
        if rel.name == "__init__.py":
            mod_name = ".".join(rel.parent.parts)
        else:
            mod_name = ".".join(rel.with_suffix("").parts)
        module = importlib.import_module(mod_name)
        exports = getattr(module, "__all__", None)
        if exports is None:
            continue
        for symbol in exports:
            assert hasattr(module, symbol), f"{mod_name}.__all__ lists missing symbol '{symbol}'"


def test_no_wildcard_imports_in_src_and_app():
    py_files = _iter_python_files("src", "app")
    assert py_files
    offenders: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if any(alias.name == "*" for alias in node.names):
                    offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not offenders, f"Wildcard imports found: {offenders}"


def test_notebooks_and_fixture_json_valid():
    notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
    assert notebooks
    for nb_path in notebooks:
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        assert isinstance(data, dict)
        assert data.get("nbformat") == 4, f"{nb_path.name} has nbformat={data.get('nbformat')}"

    fixture_jsons = sorted((ROOT / "tests" / "fixtures").rglob("*.json"))
    assert fixture_jsons
    for jf in fixture_jsons:
        parsed = json.loads(jf.read_text(encoding="utf-8"))
        assert parsed is not None


def test_openapi_covers_all_api_routes():
    api_app = create_app()
    status, _, body = asyncio.run(_asgi_get(api_app, "/openapi.json"))
    assert status == 200
    schema = json.loads(body.decode("utf-8"))
    paths = schema.get("paths", {})
    assert isinstance(paths, dict)

    ignored = {"/openapi.json", "/docs", "/redoc"}
    for route in api_app.routes:
        route_path = getattr(route, "path", None)
        methods = getattr(route, "methods", None)
        if not route_path or not methods or route_path in ignored:
            continue
        assert route_path in paths, f"Route {route_path} missing from OpenAPI schema"
        spec_methods = {m.upper() for m in paths[route_path].keys()}
        http_methods = {m.upper() for m in methods if m.upper() not in {"HEAD", "OPTIONS"}}
        assert http_methods.issubset(spec_methods), (
            f"Route {route_path} methods {http_methods} not covered by OpenAPI {spec_methods}"
        )
