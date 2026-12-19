"""Starlette REST API for slotting, routing, ERP validation, and What-If simulation."""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import inspect
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse
from starlette.routing import Route

from config import CONFIG, PickingConfig, SimulationConfig, TruckConfig, WarehouseConfig
from src.calibration.fit_parameters import fallback_params
from src.erp.io import _REQUIRED_IMPORT_TABLES, import_folder
from src.policies.batching import BATCHING_RULES
from src.policies.dispatch import DISPATCH_RULES
from src.policies.slotting import abc_slotting, assign_slots, assignment_cost
from src.simulation.catalog import build_catalog
from src.simulation.engine import ROUTING_RULES, Policies, StochasticStreams, run_simulation
from src.simulation.orders import generate_demand_and_orders
from src.simulation.trucks import build_truck_schedule
from src.simulation.warehouse import build_slots

__all__ = ["API_VERSION", "app", "create_app", "main"]

API_VERSION = "1.0.0"
_ROOT = Path(__file__).resolve().parents[2]
_MINI_FIXTURE_DIR = _ROOT / "tests" / "fixtures" / "replay_mini"
_SUPPORTED_ROUTING_METHODS = ("s_shape", "nn_2opt", "nn_or_opt", "congestion_aware")
_SUPPORTED_LOADING_METHODS = ("fifo", "triage")


class _ValidationError(ValueError):
    """Raised when a JSON payload fails schema or domain validation."""


def _json_safe(value: Any) -> Any:
    """Recursively convert numpy/pandas scalars and non-finite floats into JSON-safe values."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(v) for v in value.tolist()]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if value is pd.NA:
        return None
    return value


def _validation_error(detail: str) -> JSONResponse:
    return JSONResponse({"detail": detail}, status_code=422)


async def _parse_json_object(request: Request, *, allow_empty: bool = False) -> dict[str, Any]:
    raw = await request.body()
    if not raw or not raw.strip():
        if allow_empty:
            return {}
        raise _ValidationError("Request body must be a non-empty JSON object")
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _ValidationError(f"Malformed JSON payload: {exc}") from exc
    if not isinstance(parsed, dict):
        raise _ValidationError("JSON body must be an object")
    return parsed


def _require_bool(val: Any, field: str) -> bool:
    if not isinstance(val, bool):
        raise _ValidationError(f"Field '{field}' must be a boolean")
    return val


def _require_finite_float(val: Any, field: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise _ValidationError(f"Field '{field}' must be a finite number")
    f = float(val)
    if not math.isfinite(f):
        raise _ValidationError(f"Field '{field}' must be finite")
    return f


def _require_positive_int(val: Any, field: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise _ValidationError(f"Field '{field}' must be an integer >= 1")
    return int(val)


def _require_nonempty_str(val: Any, field: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise _ValidationError(f"Field '{field}' must be a non-empty string")
    return val.strip()


def _resolve_routing_fn(method: str):
    if method not in _SUPPORTED_ROUTING_METHODS:
        raise _ValidationError(
            f"Unsupported routing method '{method}'. Supported: {list(_SUPPORTED_ROUTING_METHODS)}"
        )
    routing_mod = importlib.import_module("src.policies.routing")
    fn = getattr(routing_mod, f"route_{method}", None)
    if fn is None:
        rules = getattr(routing_mod, "ROUTING_RULES", None)
        if isinstance(rules, dict):
            fn = rules.get(method)
    if fn is None or not callable(fn):
        raise _ValidationError(
            f"Routing method '{method}' is not available in src.policies.routing"
        )
    return fn


def _build_openapi_schema() -> dict[str, Any]:
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "Warehouse Flow Optimization API",
            "version": API_VERSION,
            "description": (
                "REST API for warehouse slotting, pick-tour routing, ERP CSV validation, "
                "and paired baseline-vs-custom What-If simulation."
            ),
        },
        "paths": {
            "/health": {
                "get": {
                    "summary": "Health check",
                    "responses": {
                        "200": {
                            "description": "Service status and registered endpoints",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "object",
                                        "properties": {
                                            "status": {"type": "string"},
                                            "version": {"type": "string"},
                                            "endpoints": {
                                                "type": "array",
                                                "items": {"type": "string"},
                                            },
                                        },
                                    }
                                }
                            },
                        }
                    },
                }
            },
            "/openapi.json": {
                "get": {
                    "summary": "OpenAPI 3.1.0 schema",
                    "responses": {"200": {"description": "OpenAPI JSON document"}},
                }
            },
            "/docs": {
                "get": {
                    "summary": "Interactive API documentation",
                    "responses": {"200": {"description": "Swagger UI HTML page"}},
                }
            },
            "/optimize/slotting": {
                "post": {
                    "summary": "Optimize SKU-to-slot assignment",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["catalog", "slots"],
                                    "properties": {
                                        "catalog": {"type": "array", "items": {"type": "object"}},
                                        "slots": {"type": "array", "items": {"type": "object"}},
                                        "scores": {"type": "array", "items": {"type": "number"}},
                                        "demand": {
                                            "type": "object",
                                            "additionalProperties": {"type": "number"},
                                        },
                                        "exact": {"type": "boolean"},
                                    },
                                }
                            }
                        },
                    },
                    "responses": {
                        "200": {"description": "Optimal slot assignments and objective cost"},
                        "422": {"description": "Validation or capacity feasibility error"},
                    },
                }
            },
            "/optimize/route": {
                "post": {
                    "summary": "Optimize a pick tour route",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["stops"],
                                    "properties": {
                                        "stops": {"type": "array", "items": {"type": "object"}},
                                        "dock_x": {"type": "number"},
                                        "cross_aisle_ys": {
                                            "type": "array",
                                            "items": {"type": "number"},
                                        },
                                        "method": {"type": "string"},
                                        "aisle_congestion": {},
                                    },
                                }
                            }
                        },
                    },
                    "responses": {
                        "200": {"description": "Ordered stops and route distance in meters"},
                        "422": {"description": "Validation error"},
                    },
                }
            },
            "/erp/validate": {
                "post": {
                    "summary": "Validate ERP CSV tables or row records",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["tables"],
                                    "properties": {
                                        "tables": {"type": "object"},
                                        "mapping": {"type": "object"},
                                    },
                                }
                            }
                        },
                    },
                    "responses": {
                        "200": {"description": "Validation report, counts, and rejects"},
                        "422": {"description": "Malformed request payload"},
                    },
                }
            },
            "/simulate/whatif": {
                "post": {
                    "summary": "Run paired baseline vs custom What-If simulation and ROI",
                    "requestBody": {
                        "required": False,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "n_pickers": {"type": "integer"},
                                        "n_load_teams": {"type": "integer"},
                                        "release_horizon_h": {"type": "number"},
                                        "staging_capacity": {"type": "integer"},
                                        "dispatch": {"type": "string"},
                                        "batching": {"type": "string"},
                                        "routing": {"type": "string"},
                                        "loading": {"type": "string"},
                                        "cross_train_loading": {"type": "boolean"},
                                        "eval_days": {"type": "integer"},
                                        "use_mini_fixture": {"type": "boolean"},
                                        "roi_params": {"type": "object"},
                                    },
                                }
                            }
                        },
                    },
                    "responses": {
                        "200": {"description": "Baseline/custom KPIs, delta, and ROI"},
                        "422": {"description": "Invalid simulation parameter"},
                    },
                }
            },
            "/reports/executive": {
                "get": {
                    "summary": "Generate standalone executive report (HTML, Markdown, or JSON)",
                    "parameters": [
                        {
                            "name": "lang",
                            "in": "query",
                            "required": False,
                            "schema": {"type": "string", "enum": ["en", "tr"], "default": "en"},
                        },
                        {
                            "name": "format",
                            "in": "query",
                            "required": False,
                            "schema": {
                                "type": "string",
                                "enum": ["html", "md", "json"],
                                "default": "html",
                            },
                        },
                    ],
                    "responses": {
                        "200": {"description": "Executive report in requested format"},
                        "422": {"description": "Invalid lang or format query parameter"},
                    },
                }
            },
        },
    }


async def health(request: Request) -> JSONResponse:
    endpoints = [
        "/health",
        "/openapi.json",
        "/docs",
        "/optimize/slotting",
        "/optimize/route",
        "/erp/validate",
        "/simulate/whatif",
        "/reports/executive",
    ]
    return JSONResponse({"status": "ok", "version": API_VERSION, "endpoints": endpoints})


async def openapi_json(request: Request) -> JSONResponse:
    return JSONResponse(_build_openapi_schema())


async def docs(request: Request) -> HTMLResponse:
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Warehouse Flow Optimization API v{API_VERSION}</title>
  <link rel="stylesheet" href="https://unpkg.com/swagger-ui-dist@5/swagger-ui.css" />
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }}
    .offline-summary {{ max-width: 960px; margin: 24px auto; padding: 20px 24px; background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; }}
    .offline-summary h1 {{ margin-top: 0; font-size: 1.4rem; }}
    .endpoint {{ margin: 10px 0; padding: 8px 12px; background: #f1f5f9; border-radius: 6px; }}
    .method {{ font-weight: 700; color: #0369a1; margin-right: 8px; }}
  </style>
</head>
<body>
  <div id="swagger-ui"></div>
  <div id="offline-fallback" class="offline-summary">
    <h1>Warehouse Flow Optimization API (v{API_VERSION})</h1>
    <p>OpenAPI schema: <a href="/openapi.json">/openapi.json</a></p>
    <div class="endpoint"><span class="method">GET</span><code>/health</code> &mdash; Service status and available endpoints</div>
    <div class="endpoint"><span class="method">GET</span><code>/openapi.json</code> &mdash; OpenAPI 3.1.0 schema</div>
    <div class="endpoint"><span class="method">GET</span><code>/docs</code> &mdash; Interactive Swagger UI &amp; offline endpoint summary</div>
    <div class="endpoint"><span class="method">POST</span><code>/optimize/slotting</code> &mdash; Cold/heavy-constrained SKU-to-slot assignment</div>
    <div class="endpoint"><span class="method">POST</span><code>/optimize/route</code> &mdash; Pick-tour routing optimization</div>
    <div class="endpoint"><span class="method">POST</span><code>/erp/validate</code> &mdash; Validate ERP master &amp; delivery tables</div>
    <div class="endpoint"><span class="method">POST</span><code>/simulate/whatif</code> &mdash; Paired baseline vs custom simulation &amp; ROI</div>
    <div class="endpoint"><span class="method">GET</span><code>/reports/executive</code> &mdash; Standalone HTML/Markdown/JSON executive summary report</div>
  </div>
  <script src="https://unpkg.com/swagger-ui-dist@5/swagger-ui-bundle.js"></script>
  <script>
    if (window.SwaggerUIBundle) {{
      window.SwaggerUIBundle({{ url: '/openapi.json', dom_id: '#swagger-ui' }});
      document.getElementById('offline-fallback').style.display = 'none';
    }}
  </script>
</body>
</html>
"""
    return HTMLResponse(html)


def _check_slotting_feasibility(catalog_df: pd.DataFrame, slots_df: pd.DataFrame) -> None:
    if len(catalog_df) > len(slots_df):
        raise _ValidationError(
            f"{len(catalog_df)} SKUs do not fit in {len(slots_df)} slots"
        )
    for zone_is_cold, zone_name in ((True, "chilled"), (False, "ambient")):
        z_skus = catalog_df[catalog_df["is_cold"] == zone_is_cold]
        z_slots = slots_df[slots_df["is_cold"] == zone_is_cold]
        if len(z_skus) > len(z_slots):
            raise _ValidationError(
                f"{zone_name} zone holds {len(z_slots)} slots but needs {len(z_skus)}"
            )
        n_heavy = int(z_skus["is_heavy"].sum())
        n_ground = int(z_slots["is_ground"].sum())
        if n_heavy > n_ground:
            raise _ValidationError(
                f"{zone_name} zone holds {n_ground} ground slots but needs {n_heavy} for heavy SKUs"
            )


async def optimize_slotting(request: Request) -> JSONResponse:
    try:
        payload = await _parse_json_object(request)
        raw_catalog = payload.get("catalog")
        raw_slots = payload.get("slots")
        if not isinstance(raw_catalog, list) or not raw_catalog:
            raise _ValidationError("Field 'catalog' must be a non-empty list")
        if not isinstance(raw_slots, list) or not raw_slots:
            raise _ValidationError("Field 'slots' must be a non-empty list")

        cat_rows: list[dict[str, Any]] = []
        seen_skus: set[str] = set()
        for idx, item in enumerate(raw_catalog):
            if not isinstance(item, dict):
                raise _ValidationError(f"catalog[{idx}] must be an object")
            for req in ("sku_id", "is_cold", "is_heavy"):
                if req not in item:
                    raise _ValidationError(f"catalog[{idx}] missing required field '{req}'")
            sku_id = _require_nonempty_str(item["sku_id"], f"catalog[{idx}].sku_id")
            if sku_id in seen_skus:
                raise _ValidationError(f"Duplicate sku_id '{sku_id}' in catalog")
            seen_skus.add(sku_id)
            cat_rows.append(
                {
                    "sku_id": sku_id,
                    "is_cold": _require_bool(item["is_cold"], f"catalog[{idx}].is_cold"),
                    "is_heavy": _require_bool(item["is_heavy"], f"catalog[{idx}].is_heavy"),
                }
            )

        slot_rows: list[dict[str, Any]] = []
        seen_slots: set[str] = set()
        for idx, item in enumerate(raw_slots):
            if not isinstance(item, dict):
                raise _ValidationError(f"slots[{idx}] must be an object")
            for req in ("slot_id", "is_cold", "is_ground", "dock_distance"):
                if req not in item:
                    raise _ValidationError(f"slots[{idx}] missing required field '{req}'")
            slot_id = _require_nonempty_str(item["slot_id"], f"slots[{idx}].slot_id")
            if slot_id in seen_slots:
                raise _ValidationError(f"Duplicate slot_id '{slot_id}' in slots")
            seen_slots.add(slot_id)
            dock_dist = _require_finite_float(
                item["dock_distance"], f"slots[{idx}].dock_distance"
            )
            if dock_dist < 0:
                raise _ValidationError(f"slots[{idx}].dock_distance must be >= 0")
            slot_rows.append(
                {
                    "slot_id": slot_id,
                    "is_cold": _require_bool(item["is_cold"], f"slots[{idx}].is_cold"),
                    "is_ground": _require_bool(item["is_ground"], f"slots[{idx}].is_ground"),
                    "dock_distance": dock_dist,
                }
            )

        if "scores" in payload and payload["scores"] is not None:
            raw_scores = payload["scores"]
            if not isinstance(raw_scores, list) or len(raw_scores) != len(cat_rows):
                raise _ValidationError(
                    "Field 'scores' must be a list matching the length of 'catalog'"
                )
            scores = np.array(
                [_require_finite_float(v, f"scores[{i}]") for i, v in enumerate(raw_scores)],
                dtype=float,
            )
            if (scores < 0).any():
                raise _ValidationError("Field 'scores' values must be >= 0")
        elif "demand" in payload and payload["demand"] is not None:
            raw_demand = payload["demand"]
            if not isinstance(raw_demand, dict):
                raise _ValidationError("Field 'demand' must be an object mapping sku_id -> demand")
            scores = np.array(
                [
                    _require_finite_float(raw_demand.get(r["sku_id"], 0.0), f"demand[{r['sku_id']}]")
                    for r in cat_rows
                ],
                dtype=float,
            )
            if (scores < 0).any():
                raise _ValidationError("Field 'demand' values must be >= 0")
        else:
            scores = np.ones(len(cat_rows), dtype=float)

        exact: bool | None = None
        if "exact" in payload and payload["exact"] is not None:
            exact = _require_bool(payload["exact"], "exact")

        catalog_df = pd.DataFrame(cat_rows)
        slots_df = pd.DataFrame(slot_rows)
        _check_slotting_feasibility(catalog_df, slots_df)

        try:
            assigned = assign_slots(catalog_df, slots_df, scores, exact=exact)
        except ValueError as exc:
            raise _ValidationError(str(exc)) from exc

        cost = assignment_cost(assigned, slots_df, scores)
        assignments = [
            {
                "sku_id": str(row.sku_id),
                "slot_id": str(row.slot_id),
                "score": float(row.score),
            }
            for row in assigned.itertuples(index=False)
        ]
        return JSONResponse(
            _json_safe(
                {
                    "n_skus": len(assignments),
                    "objective_cost": float(cost),
                    "assignments": assignments,
                }
            )
        )
    except _ValidationError as exc:
        return _validation_error(str(exc))


async def optimize_route(request: Request) -> JSONResponse:
    try:
        payload = await _parse_json_object(request)
        raw_stops = payload.get("stops")
        if not isinstance(raw_stops, list) or not raw_stops:
            raise _ValidationError("Field 'stops' must be a non-empty list")

        xs: list[float] = []
        ys: list[float] = []
        stop_ids: list[str] = []
        for idx, item in enumerate(raw_stops):
            if not isinstance(item, dict):
                raise _ValidationError(f"stops[{idx}] must be an object")
            if "x" not in item or "y" not in item:
                raise _ValidationError(f"stops[{idx}] must include 'x' and 'y'")
            xs.append(_require_finite_float(item["x"], f"stops[{idx}].x"))
            ys.append(_require_finite_float(item["y"], f"stops[{idx}].y"))
            sid = item.get("id")
            if sid is None:
                stop_ids.append(f"stop_{idx}")
            else:
                stop_ids.append(_require_nonempty_str(str(sid), f"stops[{idx}].id"))

        dock_x = CONFIG.warehouse.dock_x
        if "dock_x" in payload and payload["dock_x"] is not None:
            dock_x = _require_finite_float(payload["dock_x"], "dock_x")

        cross_aisle_ys = None
        if "cross_aisle_ys" in payload and payload["cross_aisle_ys"] is not None:
            raw_cross = payload["cross_aisle_ys"]
            if not isinstance(raw_cross, list) or not raw_cross:
                raise _ValidationError("Field 'cross_aisle_ys' must be a non-empty list")
            cross_aisle_ys = tuple(
                _require_finite_float(v, f"cross_aisle_ys[{i}]")
                for i, v in enumerate(raw_cross)
            )

        method = payload.get("method", "nn_2opt")
        if not isinstance(method, str) or not method.strip():
            raise _ValidationError("Field 'method' must be a non-empty string")
        method = method.strip()
        fn = _resolve_routing_fn(method)

        aisle_congestion = payload.get("aisle_congestion")
        if aisle_congestion is not None:
            if isinstance(aisle_congestion, dict):
                normalized: dict[float, float] = {}
                for k, v in aisle_congestion.items():
                    try:
                        fk = float(k)
                    except (TypeError, ValueError) as exc:
                        raise _ValidationError(
                            f"aisle_congestion key '{k}' must be numeric"
                        ) from exc
                    if not math.isfinite(fk):
                        raise _ValidationError("aisle_congestion keys must be finite")
                    normalized[fk] = _require_finite_float(v, f"aisle_congestion[{k}]")
                aisle_congestion = normalized
            elif isinstance(aisle_congestion, list):
                aisle_congestion = [
                    _require_finite_float(v, f"aisle_congestion[{i}]")
                    for i, v in enumerate(aisle_congestion)
                ]
            else:
                raise _ValidationError("Field 'aisle_congestion' must be an object or list")

        kwargs: dict[str, Any] = {"dock_x": dock_x, "cross_aisle_ys": cross_aisle_ys}
        sig = inspect.signature(fn)
        if aisle_congestion is not None and "aisle_congestion" in sig.parameters:
            kwargs["aisle_congestion"] = aisle_congestion

        try:
            order_arr, dist = fn(
                np.asarray(xs, dtype=float), np.asarray(ys, dtype=float), **kwargs
            )
        except ValueError as exc:
            raise _ValidationError(str(exc)) from exc
        order = [int(i) for i in np.asarray(order_arr, dtype=int).tolist()]
        ordered_ids = [stop_ids[i] for i in order]

        return JSONResponse(
            _json_safe(
                {
                    "method": method,
                    "order": order,
                    "stop_ids": ordered_ids,
                    "distance_m": float(dist),
                }
            )
        )
    except _ValidationError as exc:
        return _validation_error(str(exc))


async def erp_validate(request: Request) -> JSONResponse:
    try:
        payload = await _parse_json_object(request)
        raw_tables = payload.get("tables")
        if not isinstance(raw_tables, dict):
            raise _ValidationError("Field 'tables' must be an object mapping table names to CSV or rows")

        raw_mapping = payload.get("mapping")
        if raw_mapping is not None and not isinstance(raw_mapping, dict):
            raise _ValidationError("Field 'mapping' must be an object when provided")

        for name, data in raw_tables.items():
            if not isinstance(name, str) or not name.strip():
                raise _ValidationError("Table names in 'tables' must be non-empty strings")
            if not isinstance(data, (str, list)):
                raise _ValidationError(
                    f"tables['{name}'] must be a CSV string or list of row objects"
                )
            if isinstance(data, list) and any(not isinstance(r, dict) for r in data):
                raise _ValidationError(f"tables['{name}'] list entries must all be objects")

        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            row_counts: dict[str, int] = {}

            for name, data in raw_tables.items():
                filename = name if name.lower().endswith(".csv") else f"{name}.csv"
                out_path = tmp_dir / Path(filename).name
                if isinstance(data, str):
                    out_path.write_text(data, encoding="utf-8")
                    try:
                        row_counts[Path(filename).stem] = int(len(pd.read_csv(out_path)))
                    except Exception:
                        row_counts[Path(filename).stem] = 0
                else:
                    df = pd.DataFrame(data)
                    df.to_csv(out_path, index=False, lineterminator="\n")
                    row_counts[Path(filename).stem] = int(len(df))

            mapping_path: Path | None = None
            table_aliases: dict[str, str] = {}
            if raw_mapping is not None:
                mapping_path = tmp_dir / "mapping.json"
                mapping_path.write_text(json.dumps(raw_mapping), encoding="utf-8")
                aliases = raw_mapping.get("tables", {})
                if isinstance(aliases, dict):
                    table_aliases = {str(k): str(v) for k, v in aliases.items()}

            missing_tables = [
                t
                for t in _REQUIRED_IMPORT_TABLES
                if not (tmp_dir / Path(table_aliases.get(t, f"{t}.csv")).name).exists()
            ]
            if missing_tables:
                return JSONResponse(
                    _json_safe(
                        {
                            "valid": False,
                            "missing_tables": missing_tables,
                            "counts": row_counts,
                            "reject_count": 0,
                            "rejects": [],
                        }
                    )
                )

            try:
                imported = import_folder(tmp_dir, mapping_path=mapping_path)
            except Exception as exc:
                return JSONResponse(
                    _json_safe(
                        {
                            "valid": False,
                            "missing_tables": [],
                            "counts": row_counts,
                            "reject_count": 1,
                            "rejects": [
                                {
                                    "table": "import",
                                    "row_index": -1,
                                    "reason": str(exc),
                                    "raw_row": "{}",
                                }
                            ],
                        }
                    )
                )

            rejects_df = imported["rejects"]
            rejects_list = rejects_df.to_dict(orient="records")
            reject_count = int(len(rejects_list))
            counts = {
                str(k): int(v)
                for k, v in imported["report"].get("rows_accepted", {}).items()
            }
            return JSONResponse(
                _json_safe(
                    {
                        "valid": reject_count == 0,
                        "missing_tables": [],
                        "counts": counts,
                        "reject_count": reject_count,
                        "rejects": rejects_list,
                    }
                )
            )
    except _ValidationError as exc:
        return _validation_error(str(exc))


def _load_mini_fixture() -> tuple[dict[str, pd.DataFrame], WarehouseConfig, TruckConfig, PickingConfig, SimulationConfig]:
    names = (
        "warehouse_slots",
        "sku_catalog",
        "orders",
        "order_lines",
        "putaway_receipts",
        "trucks",
        "slot_assignment",
    )
    tables = {n: pd.read_csv(_MINI_FIXTURE_DIR / f"{n}.csv") for n in names}
    trucks = tables["trucks"].copy()
    if "loading_time_h" not in trucks.columns:
        trucks["loading_time_h"] = 0.5
    tables["trucks"] = trucks

    wh_cfg = WarehouseConfig(
        n_aisles=4,
        bays_per_aisle=6,
        levels=2,
        sides=2,
        n_cross_aisles=3,
        aisle_width=3.0,
        bay_depth=1.2,
        level_height=1.6,
        cross_aisle_offset=4.0,
        dock_x=0.0,
        receiving_x=0.0,
        cold_zone_aisles=(0,),
        heavy_max_level=0,
    )
    truck_cfg = dataclasses.replace(CONFIG.truck, n_docks=2, loading_time_mean_h=0.5)
    picking_cfg = dataclasses.replace(CONFIG.picking, n_pickers=2, n_putaway_workers=1)
    sim_cfg = dataclasses.replace(
        CONFIG.simulation,
        seed=7,
        training_days=0,
        warmup_days=0,
        evaluation_days=1,
        shift_start_hour=0.0,
        shift_end_hour=24.0,
    )
    return tables, wh_cfg, truck_cfg, picking_cfg, sim_cfg


def _build_fast_synthetic_context() -> tuple[dict[str, pd.DataFrame], Any, WarehouseConfig, TruckConfig, PickingConfig, SimulationConfig]:
    wh_cfg = dataclasses.replace(
        CONFIG.warehouse, n_aisles=4, bays_per_aisle=6, levels=2, cold_zone_aisles=(0,)
    )
    cat_cfg = dataclasses.replace(CONFIG.catalog, n_skus=40)
    dem_cfg = dataclasses.replace(CONFIG.demand, history_days=30, base_orders_per_day=20.0)
    sim_cfg = dataclasses.replace(CONFIG.simulation, training_days=4, warmup_days=1, evaluation_days=4)
    pick_cfg = dataclasses.replace(CONFIG.picking, n_pickers=2, n_putaway_workers=1)
    truck_cfg = dataclasses.replace(CONFIG.truck, n_docks=2)

    rng = np.random.default_rng(sim_cfg.seed)
    cal = fallback_params()
    slots = build_slots(wh_cfg)
    catalog = build_catalog(cal, rng, cat_cfg, dem_cfg)
    gen = generate_demand_and_orders(catalog, cal, rng, demand_cfg=dem_cfg, sim_cfg=sim_cfg)
    trucks = build_truck_schedule(dem_cfg.history_days + 3, rng, truck_cfg=truck_cfg, start_date=gen.start_date)

    abc_assign = abc_slotting(catalog, slots, gen.daily_demand)
    visits = gen.daily_demand.groupby("sku_id")["demand"].sum().reindex(catalog["sku_id"], fill_value=0.0)
    urg_share = pd.Series(0.15, index=catalog["sku_id"])
    urg_assign = abc_slotting(catalog, slots, gen.daily_demand)

    tables = {
        "warehouse_slots": slots,
        "sku_catalog": catalog,
        "daily_demand": gen.daily_demand,
        "orders": gen.orders,
        "order_lines": gen.order_lines,
        "trucks": trucks,
        "putaway_receipts": gen.receipts,
        "_meta": pd.DataFrame([{"seed": sim_cfg.seed, "window_start_day": gen.window_start_day}]),
    }
    ctx = SimpleNamespace(
        abc_assignment=abc_assign,
        urgency_assignment=urg_assign,
        forecast_visits=visits,
        urgency_share=urg_share,
    )
    return tables, ctx, wh_cfg, truck_cfg, pick_cfg, sim_cfg


async def simulate_whatif(request: Request) -> JSONResponse:
    from app.whatif import compute_roi, run_whatif_comparison

    try:
        payload = await _parse_json_object(request, allow_empty=True)

        use_mini_fixture = True
        if "use_mini_fixture" in payload and payload["use_mini_fixture"] is not None:
            use_mini_fixture = _require_bool(payload["use_mini_fixture"], "use_mini_fixture")

        default_pickers = 2 if use_mini_fixture else CONFIG.picking.n_pickers
        default_eval_days = 1 if use_mini_fixture else 7

        n_pickers = default_pickers
        if "n_pickers" in payload and payload["n_pickers"] is not None:
            n_pickers = _require_positive_int(payload["n_pickers"], "n_pickers")

        n_load_teams = CONFIG.truck.n_load_teams
        if "n_load_teams" in payload and payload["n_load_teams"] is not None:
            n_load_teams = _require_positive_int(payload["n_load_teams"], "n_load_teams")

        release_horizon_h = CONFIG.policy.release_horizon_h
        if "release_horizon_h" in payload and payload["release_horizon_h"] is not None:
            release_horizon_h = _require_finite_float(
                payload["release_horizon_h"], "release_horizon_h"
            )
            if release_horizon_h <= 0:
                raise _ValidationError("Field 'release_horizon_h' must be > 0")

        staging_capacity = CONFIG.truck.staging_capacity_orders
        if "staging_capacity" in payload and payload["staging_capacity"] is not None:
            staging_capacity = _require_positive_int(
                payload["staging_capacity"], "staging_capacity"
            )

        dispatch = str(payload.get("dispatch", "triage"))
        if dispatch not in DISPATCH_RULES:
            raise _ValidationError(
                f"Invalid dispatch '{dispatch}'. Supported: {sorted(DISPATCH_RULES)}"
            )

        batching = str(payload.get("batching", "savings"))
        if batching not in BATCHING_RULES:
            raise _ValidationError(
                f"Invalid batching '{batching}'. Supported: {sorted(BATCHING_RULES)}"
            )

        routing = str(payload.get("routing", "nn_2opt"))
        if routing not in ROUTING_RULES:
            raise _ValidationError(
                f"Invalid routing '{routing}'. Supported: {sorted(ROUTING_RULES)}"
            )

        loading = str(payload.get("loading", "triage"))
        if loading not in _SUPPORTED_LOADING_METHODS:
            raise _ValidationError(
                f"Invalid loading '{loading}'. Supported: {list(_SUPPORTED_LOADING_METHODS)}"
            )

        cross_train_loading = False
        if "cross_train_loading" in payload and payload["cross_train_loading"] is not None:
            cross_train_loading = _require_bool(
                payload["cross_train_loading"], "cross_train_loading"
            )

        eval_days = default_eval_days
        if "eval_days" in payload and payload["eval_days"] is not None:
            eval_days = _require_positive_int(payload["eval_days"], "eval_days")

        raw_roi = payload.get("roi_params") or {}
        if not isinstance(raw_roi, dict):
            raise _ValidationError("Field 'roi_params' must be an object")

        if use_mini_fixture:
            tables, wh_cfg, truck_cfg, pick_cfg, sim_cfg = _load_mini_fixture()
            orders = tables["orders"]
            lines = tables["order_lines"]
            merged = lines.merge(orders[["order_id", "day"]], on="order_id", how="left")
            daily_demand = (
                merged.groupby(["day", "sku_id"], as_index=False)["units"]
                .sum()
                .rename(columns={"units": "demand"})
            )
            daily_demand["date"] = pd.Timestamp("2023-01-02") + pd.to_timedelta(
                daily_demand["day"], unit="D"
            )
            abc_assign = abc_slotting(
                tables["sku_catalog"], tables["warehouse_slots"], daily_demand
            )
            max_pickers = max(int(pick_cfg.n_pickers), n_pickers)
            run_sim_cfg = dataclasses.replace(sim_cfg, evaluation_days=max(1, eval_days))
            streams = StochasticStreams.build(
                (run_sim_cfg.window_days + 2) * 86400.0,
                max_pickers,
                run_sim_cfg.seed + 777,
                pick_cfg,
            )

            base_res = run_simulation(
                slots=tables["warehouse_slots"],
                catalog=tables["sku_catalog"],
                orders=orders,
                order_lines=lines,
                receipts=tables["putaway_receipts"],
                truck_schedule=tables["trucks"],
                policies=Policies(
                    slot_assignment=abc_assign,
                    dispatch="edd",
                    batching="sequential",
                    routing="s_shape",
                    loading="fifo",
                    name="mini_baseline",
                ),
                streams=streams,
                window_start_day=0,
                sim_cfg=run_sim_cfg,
                picking_cfg=pick_cfg,
                truck_cfg=truck_cfg,
                warehouse_cfg=wh_cfg,
            )

            custom_pick = dataclasses.replace(pick_cfg, n_pickers=n_pickers)
            custom_truck = dataclasses.replace(
                truck_cfg,
                n_load_teams=n_load_teams,
                staging_capacity_orders=staging_capacity,
            )
            custom_policy = dataclasses.replace(
                CONFIG.policy, release_horizon_h=release_horizon_h
            )
            custom_res = run_simulation(
                slots=tables["warehouse_slots"],
                catalog=tables["sku_catalog"],
                orders=orders,
                order_lines=lines,
                receipts=tables["putaway_receipts"],
                truck_schedule=tables["trucks"],
                policies=Policies(
                    slot_assignment=abc_assign,
                    dispatch=dispatch,
                    batching=batching,
                    routing=routing,
                    loading=loading,
                    cross_train_loading=cross_train_loading,
                    name="mini_custom",
                ),
                streams=streams,
                window_start_day=0,
                sim_cfg=run_sim_cfg,
                picking_cfg=custom_pick,
                truck_cfg=custom_truck,
                policy_cfg=custom_policy,
                warehouse_cfg=wh_cfg,
            )
            baseline_kpis = base_res.kpis
            custom_kpis = custom_res.kpis
            base_pickers = pick_cfg.n_pickers
            base_loaders = truck_cfg.n_load_teams
        else:
            tables, ctx, wh_cfg, truck_cfg, pick_cfg, sim_cfg = _build_fast_synthetic_context()
            comp = run_whatif_comparison(
                tables,
                ctx,
                n_pickers=n_pickers,
                n_load_teams=n_load_teams,
                release_horizon_h=release_horizon_h,
                staging_capacity=staging_capacity,
                dispatch=dispatch,
                batching=batching,
                routing=routing,
                loading=loading,
                cross_train_loading=cross_train_loading,
                eval_days=min(eval_days, sim_cfg.evaluation_days),
                warehouse_cfg=wh_cfg,
                base_sim_cfg=sim_cfg,
                picking_cfg=pick_cfg,
                truck_cfg=truck_cfg,
            )
            baseline_kpis = comp["baseline"]
            custom_kpis = comp["custom"]
            base_pickers = pick_cfg.n_pickers
            base_loaders = truck_cfg.n_load_teams

        base_on_time = float(baseline_kpis.get("on_time_rate") or 0.0)
        cust_on_time = float(custom_kpis.get("on_time_rate") or 0.0)
        if math.isnan(base_on_time):
            base_on_time = 0.0
        if math.isnan(cust_on_time):
            cust_on_time = 0.0
        delta_on_time = cust_on_time - base_on_time

        orders_measured = float(baseline_kpis.get("orders_measured") or 0.0)
        default_opd = orders_measured / max(float(eval_days), 1.0)
        orders_per_day = _require_finite_float(
            raw_roi.get("orders_per_day", default_opd), "roi_params.orders_per_day"
        )
        late_penalty = _require_finite_float(
            raw_roi.get("late_penalty_per_order", 25.0), "roi_params.late_penalty_per_order"
        )
        picker_cost = _require_finite_float(
            raw_roi.get("picker_hourly_cost", 22.0), "roi_params.picker_hourly_cost"
        )
        shift_hours = _require_finite_float(
            raw_roi.get("shift_hours", 17.0), "roi_params.shift_hours"
        )
        working_days = _require_positive_int(
            raw_roi.get("working_days_per_year", 300), "roi_params.working_days_per_year"
        )
        base_dist = float(baseline_kpis.get("total_distance_km") or 0.0)
        cust_dist = float(custom_kpis.get("total_distance_km") or 0.0)
        default_cap_gain = ((base_dist - cust_dist) / base_dist * 100.0) if base_dist > 0 else 0.0
        capacity_gain_pct = _require_finite_float(
            raw_roi.get("capacity_gain_pct", default_cap_gain),
            "roi_params.capacity_gain_pct",
        )

        roi = compute_roi(
            orders_per_day=orders_per_day,
            baseline_on_time=base_on_time,
            optimized_on_time=cust_on_time,
            late_penalty_per_order=late_penalty,
            picker_hourly_cost=picker_cost,
            shift_hours=shift_hours,
            working_days_per_year=working_days,
            n_pickers_baseline=base_pickers,
            n_pickers_custom=n_pickers,
            n_load_teams_baseline=base_loaders,
            n_load_teams_custom=n_load_teams,
            capacity_gain_pct=capacity_gain_pct,
        )

        return JSONResponse(
            _json_safe(
                {
                    "baseline": baseline_kpis,
                    "custom": custom_kpis,
                    "delta_on_time": delta_on_time,
                    "roi": roi,
                }
            )
        )
    except _ValidationError as exc:
        return _validation_error(str(exc))


async def executive_report(request: Request):
    from src.reporting.executive import (
        build_executive_report_data,
        render_executive_html,
        render_executive_markdown,
    )

    lang = request.query_params.get("lang", "en").lower()
    fmt = request.query_params.get("format", "html").lower()
    if lang not in ("en", "tr"):
        return _validation_error(f"Invalid lang '{lang}'. Supported: ['en', 'tr']")
    if fmt not in ("html", "md", "json"):
        return _validation_error(f"Invalid format '{fmt}'. Supported: ['html', 'md', 'json']")

    data = build_executive_report_data()
    if fmt == "json":
        return JSONResponse(_json_safe(data))
    if fmt == "md":
        return PlainTextResponse(render_executive_markdown(data, lang=lang), media_type="text/markdown")
    return HTMLResponse(render_executive_html(data, lang=lang))


def create_app() -> Starlette:
    """Build and configure the Starlette ASGI application."""
    routes = [
        Route("/health", health, methods=["GET"]),
        Route("/openapi.json", openapi_json, methods=["GET"]),
        Route("/docs", docs, methods=["GET"]),
        Route("/optimize/slotting", optimize_slotting, methods=["POST"]),
        Route("/optimize/route", optimize_route, methods=["POST"]),
        Route("/erp/validate", erp_validate, methods=["POST"]),
        Route("/simulate/whatif", simulate_whatif, methods=["POST"]),
        Route("/reports/executive", executive_report, methods=["GET"]),
    ]
    return Starlette(debug=False, routes=routes)


app = create_app()


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Warehouse Flow Optimization REST API server."
    )
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_cli().parse_args(argv)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
