"""Tests for Phase 5A REST API (Starlette) and pure-Python ERP workflow."""

from __future__ import annotations

import asyncio
import io
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from app.erp_workflow import (
    REQUIRED_ERP_TABLES,
    build_erp_template_zip,
    load_erp_uploads,
    run_erp_optimization_pipeline,
)
from src.api.app import app, create_app

ROOT = Path(__file__).resolve().parents[1]


async def _call_asgi_async(
    asgi_app,
    method: str,
    path: str,
    body: Any = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    raw_body = b""
    req_headers: list[tuple[bytes, bytes]] = []
    if body is not None:
        if isinstance(body, (bytes, bytearray)):
            raw_body = bytes(body)
        elif isinstance(body, str):
            raw_body = body.encode("utf-8")
        else:
            raw_body = json.dumps(body).encode("utf-8")
            req_headers.append((b"content-type", b"application/json"))
    if headers:
        for k, v in headers.items():
            req_headers.append((k.lower().encode("latin-1"), v.encode("latin-1")))

    clean_path, _, query = path.partition("?")
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": clean_path,
        "raw_path": clean_path.encode("ascii"),
        "query_string": query.encode("ascii"),
        "headers": req_headers,
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }

    sent = False

    async def receive() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": raw_body, "more_body": False}
        return {"type": "http.disconnect"}

    status_code = 500
    resp_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
            for k, v in message.get("headers", []):
                resp_headers[k.decode("latin-1").lower()] = v.decode("latin-1")
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    await asgi_app(scope, receive, send)
    return status_code, resp_headers, b"".join(chunks)


def call_asgi(
    asgi_app,
    method: str,
    path: str,
    body: Any = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    """Pure-Python ASGI caller using asyncio.run (no httpx required)."""
    return asyncio.run(_call_asgi_async(asgi_app, method, path, body=body, headers=headers))


# ---------------------------------------------------------------------------
# Health, OpenAPI, Docs, CLI
# ---------------------------------------------------------------------------


def test_health_openapi_and_docs():
    fresh_app = create_app()
    assert fresh_app is not None

    status, _, raw = call_asgi(app, "GET", "/health")
    assert status == 200
    data = json.loads(raw)
    assert data["status"] == "ok"
    assert data["version"] == "1.0.0"
    for route in ("/health", "/openapi.json", "/docs", "/optimize/slotting", "/optimize/route", "/erp/validate", "/simulate/whatif", "/reports/executive"):
        assert route in data["endpoints"]

    status, _, raw = call_asgi(app, "GET", "/openapi.json")
    assert status == 200
    spec = json.loads(raw)
    assert spec["openapi"] == "3.1.0"
    assert "/optimize/slotting" in spec["paths"]
    assert "/simulate/whatif" in spec["paths"]
    assert "/reports/executive" in spec["paths"]

    status, headers, raw = call_asgi(app, "GET", "/docs")
    assert status == 200
    assert "text/html" in headers.get("content-type", "")
    html = raw.decode("utf-8")
    assert "swagger-ui" in html
    assert "/openapi.json" in html
    assert "offline-fallback" in html


def test_api_module_cli_help():
    proc = subprocess.run(
        [sys.executable, "-m", "src.api.app", "--help"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0
    assert "--host" in proc.stdout
    assert "--port" in proc.stdout


# ---------------------------------------------------------------------------
# /optimize/slotting
# ---------------------------------------------------------------------------


def test_optimize_slotting_greedy_exact_and_demand():
    catalog = [
        {"sku_id": "S_COLD", "is_cold": True, "is_heavy": False},
        {"sku_id": "S_HEAVY", "is_cold": False, "is_heavy": True},
        {"sku_id": "S_LIGHT", "is_cold": False, "is_heavy": False},
    ]
    slots = [
        {"slot_id": "C0", "is_cold": True, "is_ground": True, "dock_distance": 4.0},
        {"slot_id": "A_UP", "is_cold": False, "is_ground": False, "dock_distance": 3.0},
        {"slot_id": "A_GR", "is_cold": False, "is_ground": True, "dock_distance": 6.0},
    ]

    for exact in (False, True):
        status, _, raw = call_asgi(
            app,
            "POST",
            "/optimize/slotting",
            {"catalog": catalog, "slots": slots, "scores": [10.0, 50.0, 20.0], "exact": exact},
        )
        assert status == 200
        res = json.loads(raw)
        assert res["n_skus"] == 3
        assert res["objective_cost"] > 0
        by_sku = {a["sku_id"]: a["slot_id"] for a in res["assignments"]}
        assert by_sku["S_COLD"] == "C0"
        assert by_sku["S_HEAVY"] == "A_GR"
        assert by_sku["S_LIGHT"] == "A_UP"

    status, _, raw = call_asgi(
        app,
        "POST",
        "/optimize/slotting",
        {"catalog": catalog, "slots": slots, "demand": {"S_COLD": 5, "S_HEAVY": 12, "S_LIGHT": 3}},
    )
    assert status == 200
    assert json.loads(raw)["n_skus"] == 3


@pytest.mark.parametrize(
    "payload",
    [
        "{not valid json",
        {"catalog": [], "slots": [{"slot_id": "S1", "is_cold": False, "is_ground": True, "dock_distance": 2.0}]},
        {"catalog": [{"sku_id": "A", "is_cold": False}], "slots": [{"slot_id": "S1", "is_cold": False, "is_ground": True, "dock_distance": 2.0}]},
        {"catalog": [{"sku_id": "A", "is_cold": False, "is_heavy": False}], "slots": [{"slot_id": "S1", "is_cold": False, "is_ground": True}]},
        # Cold capacity infeasible (greedy & exact)
        {
            "catalog": [
                {"sku_id": "C1", "is_cold": True, "is_heavy": False},
                {"sku_id": "C2", "is_cold": True, "is_heavy": False},
            ],
            "slots": [
                {"slot_id": "SC1", "is_cold": True, "is_ground": True, "dock_distance": 2.0},
                {"slot_id": "SA1", "is_cold": False, "is_ground": True, "dock_distance": 3.0},
            ],
            "exact": True,
        },
        # Heavy ground capacity infeasible
        {
            "catalog": [{"sku_id": "H1", "is_cold": False, "is_heavy": True}],
            "slots": [{"slot_id": "A1", "is_cold": False, "is_ground": False, "dock_distance": 2.0}],
        },
        # Scores length mismatch
        {
            "catalog": [{"sku_id": "A", "is_cold": False, "is_heavy": False}],
            "slots": [{"slot_id": "S1", "is_cold": False, "is_ground": True, "dock_distance": 2.0}],
            "scores": [1.0, 2.0],
        },
    ],
)
def test_optimize_slotting_validation_422(payload):
    status, _, raw = call_asgi(app, "POST", "/optimize/slotting", payload)
    assert status == 422
    assert "detail" in json.loads(raw)


# ---------------------------------------------------------------------------
# /optimize/route
# ---------------------------------------------------------------------------


def test_optimize_route_methods_and_validation():
    stops = [
        {"id": "B1", "x": 3.0, "y": 8.0},
        {"id": "B2", "x": 0.0, "y": 4.0},
        {"id": "B3", "x": 6.0, "y": 5.0},
    ]
    for method in ("s_shape", "nn_2opt", "nn_or_opt", "congestion_aware"):
        payload = {
            "stops": stops,
            "dock_x": 0.0,
            "cross_aisle_ys": [0.0, 5.6, 11.2],
            "method": method,
        }
        if method == "congestion_aware":
            payload["aisle_congestion"] = {"0.0": 1.5, "3.0": 1.1, "6.0": 1.0}
        status, _, raw = call_asgi(app, "POST", "/optimize/route", payload)
        assert status == 200
        res = json.loads(raw)
        assert res["method"] == method
        assert sorted(res["order"]) == [0, 1, 2]
        assert len(res["stop_ids"]) == 3
        assert set(res["stop_ids"]) == {"B1", "B2", "B3"}
        assert res["distance_m"] > 0

    for bad in (
        {"stops": [], "method": "nn_2opt"},
        {"stops": [{"x": 1.0}], "method": "nn_2opt"},
        {"stops": stops, "method": "unknown_algo"},
        {"stops": stops, "method": "congestion_aware", "aisle_congestion": [1.0]},
    ):
        status, _, _ = call_asgi(app, "POST", "/optimize/route", bad)
        assert status == 422


# ---------------------------------------------------------------------------
# /erp/validate
# ---------------------------------------------------------------------------


def test_erp_validate_missing_valid_and_dirty():
    # 1) Missing tables -> 200 with valid=False
    status, _, raw = call_asgi(
        app,
        "POST",
        "/erp/validate",
        {"tables": {"product": [{"product_id": "P1", "volume_l": 1.0, "weight_kg": 1.0}]}},
    )
    assert status == 200
    res = json.loads(raw)
    assert res["valid"] is False
    assert "storage_bin" in res["missing_tables"]
    assert len(res["missing_tables"]) == 6

    # 2) Valid 7 tables from template zip
    zip_bytes = build_erp_template_zip()
    tables_csv: dict[str, str] = {}
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for t in REQUIRED_ERP_TABLES:
            tables_csv[t] = zf.read(f"{t}.csv").decode("utf-8")

    status, _, raw = call_asgi(app, "POST", "/erp/validate", {"tables": tables_csv})
    assert status == 200
    res = json.loads(raw)
    assert res["valid"] is True
    assert res["missing_tables"] == []
    assert res["reject_count"] == 0
    assert res["counts"]["product"] == 12

    # 3) Dirty row + mapping alias
    dirty_tables = dict(tables_csv)
    dirty_tables["items_master"] = dirty_tables.pop("product").replace("product_id", "material_code", 1)
    dirty_tables["odo_item"] += "ORD0001,99,UNKNOWN_SKU,2\n"
    status, _, raw = call_asgi(
        app,
        "POST",
        "/erp/validate",
        {
            "tables": dirty_tables,
            "mapping": {
                "tables": {"product": "items_master.csv"},
                "columns": {"product": {"material_code": "product_id"}},
            },
        },
    )
    assert status == 200
    res = json.loads(raw)
    assert res["valid"] is False
    assert res["reject_count"] == 1
    assert "unknown product_id" in res["rejects"][0]["reason"]

    # 4) Malformed payload -> 422
    status, _, _ = call_asgi(app, "POST", "/erp/validate", {"tables": "not-a-dict"})
    assert status == 422


# ---------------------------------------------------------------------------
# /simulate/whatif
# ---------------------------------------------------------------------------


def test_simulate_whatif_mini_fixture_and_validation():
    t0 = time.perf_counter()
    status, _, raw = call_asgi(
        app,
        "POST",
        "/simulate/whatif",
        {
            "n_pickers": 2,
            "n_load_teams": 1,
            "dispatch": "triage",
            "batching": "savings",
            "routing": "nn_2opt",
            "loading": "triage",
            "cross_train_loading": True,
            "use_mini_fixture": True,
            "roi_params": {"late_penalty_per_order": 30.0, "picker_hourly_cost": 25.0},
        },
    )
    elapsed = time.perf_counter() - t0
    assert status == 200
    assert elapsed < 5.0
    res = json.loads(raw)
    assert "baseline" in res and "custom" in res
    assert "delta_on_time" in res and "roi" in res
    assert res["baseline"]["orders_measured"] == 9
    assert "net_annual_value" in res["roi"]

    for bad in (
        {"n_pickers": 0},
        {"dispatch": "bogus"},
        {"routing": "bogus"},
        {"loading": "bogus"},
        {"use_mini_fixture": "yes"},
    ):
        status, _, _ = call_asgi(app, "POST", "/simulate/whatif", bad)
        assert status == 422

    status, _, raw = call_asgi(
        app,
        "POST",
        "/simulate/whatif",
        {"use_mini_fixture": False, "eval_days": 2},
    )
    assert status == 200
    synth = json.loads(raw)
    assert "baseline" in synth and "custom" in synth
    assert synth["baseline"]["orders_measured"] > 0


# ---------------------------------------------------------------------------
# Pure-Python ERP Workflow (app/erp_workflow.py)
# ---------------------------------------------------------------------------


def test_erp_workflow_is_pure_python_without_streamlit():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import app.erp_workflow; assert 'streamlit' not in sys.modules",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr


def test_erp_roundtrip_zip_import_simulate_export_and_replay():
    # 1) Template ZIP generation
    tpl_bytes = build_erp_template_zip()
    with zipfile.ZipFile(io.BytesIO(tpl_bytes)) as zf:
        names = set(zf.namelist())
        for req in REQUIRED_ERP_TABLES:
            assert f"{req}.csv" in names
        assert "mapping.yaml" in names

    # 2) Missing tables handling
    partial = load_erp_uploads({"product.csv": b"product_id\n"})
    assert partial["ok"] is False
    assert len(partial["missing_tables"]) == 6

    # 3) Full ZIP import
    loaded = load_erp_uploads({"erp_template.zip": tpl_bytes})
    assert loaded["ok"] is True
    assert loaded["missing_tables"] == []
    assert loaded["rejects"].empty
    assert loaded["counts"]["product"] == 12
    assert loaded["counts"]["outbound_delivery_order"] == 9

    # 4) Individual CSV + mapping upload with dirty row
    with zipfile.ZipFile(io.BytesIO(tpl_bytes)) as zf:
        csv_files = {f"{t}.csv": zf.read(f"{t}.csv") for t in REQUIRED_ERP_TABLES}
    csv_files["items_master.csv"] = csv_files.pop("product.csv").replace(
        b"product_id", b"sku_code", 1
    )
    csv_files["odo_item.csv"] += b"ORD0001,99,BAD_SKU,1\n"
    mapping_bytes = (
        b"tables:\n"
        b"  product: items_master.csv\n"
        b"columns:\n"
        b"  product:\n"
        b"    sku_code: product_id\n"
    )
    mapped = load_erp_uploads(csv_files, mapping_bytes=mapping_bytes)
    assert mapped["ok"] is True
    assert len(mapped["rejects"]) == 1

    # 5) Run optimization pipeline -> ERP export ZIP + 3D replay HTML
    result = run_erp_optimization_pipeline(loaded["engine_frames"])
    assert "orders_measured" in result["baseline_summary"]
    assert "orders_measured" in result["optimised_summary"]
    assert result["n_relocations"] >= 0
    assert len(result["new_slotting_df"]) == 12

    # Check cold / heavy feasibility in new_slotting_df
    slots = loaded["engine_frames"]["warehouse_slots"].set_index("slot_id")
    cat = loaded["engine_frames"]["sku_catalog"].set_index("sku_id")
    for row in result["new_slotting_df"].itertuples(index=False):
        assert bool(cat.loc[row.sku_id, "is_cold"]) == bool(slots.loc[row.slot_id, "is_cold"])
        if bool(cat.loc[row.sku_id, "is_heavy"]):
            assert bool(slots.loc[row.slot_id, "is_ground"])

    # Check exported ERP ZIP contents
    with zipfile.ZipFile(io.BytesIO(result["erp_export_zip_bytes"])) as zf:
        exported = set(zf.namelist())
        expected_exports = {
            "fixed_bin_assignment.csv",
            "outbound_delivery_order.csv",
            "warehouse_order.csv",
            "warehouse_task.csv",
            "transport_unit.csv",
        }
        assert expected_exports <= exported
        wt_df = pd.read_csv(io.BytesIO(zf.read("warehouse_task.csv")))
        assert not wt_df.empty

    # Check offline 3D replay HTML
    html = result["replay_html"]
    assert isinstance(html, str) and len(html) > 1000
    assert "__REPLAY_BUNDLE_JSON__" not in html
    assert result["replay_kpis"]["orders_created"] == 9
