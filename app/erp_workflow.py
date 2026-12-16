"""Pure-Python ERP upload, validation, optimization, and export workflow (no Streamlit)."""

from __future__ import annotations

import dataclasses
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
import zipfile

import numpy as np
import pandas as pd

from config import CONFIG, PickingConfig, SimulationConfig, TruckConfig, WarehouseConfig
from src.erp.adapter import from_generated
from src.erp.documents import build_documents_from_events
from src.erp.io import _REQUIRED_IMPORT_TABLES, _load_mapping, import_folder
from src.policies.slotting import urgency_slotting
from src.replay.events import EventLogger, slice_event_window
from src.replay.export import build_replay_bundle, render_replay_html
from src.replay.layout import build_layout
from src.simulation.engine import Policies, StochasticStreams, run_simulation

__all__ = [
    "REQUIRED_ERP_TABLES",
    "build_erp_template_zip",
    "load_erp_uploads",
    "run_erp_optimization_pipeline",
]

REQUIRED_ERP_TABLES: tuple[str, ...] = tuple(_REQUIRED_IMPORT_TABLES)

_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_FIXTURE_DIR = _ROOT / "tests" / "fixtures" / "replay_mini"

_MAPPING_TEMPLATE_YAML = """# Optional ERP CSV mapping template.
# Rename filenames under `tables` or column headers under `columns`.
tables:
  storage_bin: storage_bin.csv
  product: product.csv
  fixed_bin_assignment: fixed_bin_assignment.csv
  transport_unit: transport_unit.csv
  outbound_delivery_order: outbound_delivery_order.csv
  odo_item: odo_item.csv
  inbound_delivery: inbound_delivery.csv
"""


def _infer_warehouse_config(slots: pd.DataFrame) -> WarehouseConfig:
    if slots.empty:
        return CONFIG.warehouse

    aisle_vals = np.sort(slots["aisle"].unique())
    bay_vals = np.sort(slots["bay"].unique())
    side_vals = slots["side"].unique()
    level_vals = np.sort(slots["level"].unique())

    xs = np.sort(slots["x"].to_numpy(dtype=float))
    unique_xs = np.unique(np.round(xs, 6))
    aisle_width = (
        float(np.median(np.diff(unique_xs)))
        if unique_xs.size > 1
        else CONFIG.warehouse.aisle_width
    )

    ys = np.sort(slots["y"].to_numpy(dtype=float))
    unique_ys = np.unique(np.round(ys, 6))
    bay_depth = (
        float(np.median(np.diff(unique_ys)))
        if unique_ys.size > 1
        else CONFIG.warehouse.bay_depth
    )
    cross_aisle_offset = float(unique_ys[0]) if unique_ys.size > 0 else CONFIG.warehouse.cross_aisle_offset

    zs = np.sort(slots["z"].to_numpy(dtype=float))
    unique_zs = np.unique(np.round(zs, 6))
    level_height = (
        float(np.median(np.diff(unique_zs)))
        if unique_zs.size > 1
        else CONFIG.warehouse.level_height
    )

    dock_x = 0.0 if (unique_xs.size == 0 or np.isclose(unique_xs[0], 0.0)) else float(unique_xs[0])
    cold_aisles = tuple(sorted(int(a) for a in slots.loc[slots["is_cold"].astype(bool), "aisle"].unique()))
    ground_levels = slots.loc[slots["is_ground"].astype(bool), "level"]
    heavy_max_level = int(ground_levels.max()) if not ground_levels.empty else 0

    return WarehouseConfig(
        n_aisles=int(len(aisle_vals)),
        bays_per_aisle=int(len(bay_vals)),
        levels=int(len(level_vals)),
        sides=int(len(side_vals)),
        n_cross_aisles=CONFIG.warehouse.n_cross_aisles,
        aisle_width=aisle_width,
        bay_depth=bay_depth,
        level_height=level_height,
        cross_aisle_offset=cross_aisle_offset,
        dock_x=dock_x,
        receiving_x=dock_x,
        cold_zone_aisles=cold_aisles,
        heavy_max_level=heavy_max_level,
    )


def build_erp_template_zip(fixture_dir: Path | None = None) -> bytes:
    """Build an in-memory ZIP containing the 7 required ERP CSVs and mapping.yaml."""
    fdir = Path(fixture_dir) if fixture_dir is not None else _DEFAULT_FIXTURE_DIR
    names = (
        "sku_catalog",
        "warehouse_slots",
        "orders",
        "order_lines",
        "putaway_receipts",
        "trucks",
        "slot_assignment",
    )
    tables = {n: pd.read_csv(fdir / f"{n}.csv") for n in names}

    wh_cfg = _infer_warehouse_config(tables["warehouse_slots"])
    n_docks = max(1, min(CONFIG.truck.n_docks, len(tables["trucks"])))
    layout_json = fdir / "layout.json"
    if layout_json.exists():
        raw_layout = json.loads(layout_json.read_text(encoding="utf-8"))
        n_docks = max(1, len(raw_layout.get("doors", [])) or n_docks)
    truck_cfg = dataclasses.replace(CONFIG.truck, n_docks=n_docks)
    picking_cfg = dataclasses.replace(CONFIG.picking, n_pickers=2, n_putaway_workers=1)

    layout = build_layout(tables["warehouse_slots"], wh_cfg, truck_cfg)
    erp = from_generated(
        tables,
        layout,
        scenario="template",
        picking_cfg=picking_cfg,
        truck_cfg=truck_cfg,
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for table_name in REQUIRED_ERP_TABLES:
            csv_text = erp[table_name].to_csv(index=False, lineterminator="\n")
            zf.writestr(f"{table_name}.csv", csv_text.encode("utf-8"))
        zf.writestr("mapping.yaml", _MAPPING_TEMPLATE_YAML.encode("utf-8"))
    return buf.getvalue()


def load_erp_uploads(
    files: dict[str, bytes], mapping_bytes: bytes | None = None
) -> dict[str, Any]:
    """Unpack uploaded ERP CSVs or ZIP archive, validate, and convert to engine frames."""
    empty_rejects = pd.DataFrame(columns=["table", "row_index", "reason", "raw_row"])

    with TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        for raw_name, content in files.items():
            clean_name = Path(raw_name).name
            if not clean_name:
                continue
            if clean_name.lower().endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(content)) as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        member_path = Path(info.filename)
                        if "__MACOSX" in member_path.parts or not member_path.name:
                            continue
                        (tmp_dir / member_path.name).write_bytes(zf.read(info.filename))
            else:
                target_name = (
                    clean_name
                    if "." in clean_name
                    else f"{clean_name}.csv"
                )
                (tmp_dir / target_name).write_bytes(content)

        mapping_path: Path | None = None
        if mapping_bytes is not None:
            stripped = mapping_bytes.lstrip()
            ext = ".json" if stripped.startswith(b"{") else ".yaml"
            mapping_path = tmp_dir / f"_uploaded_mapping{ext}"
            mapping_path.write_bytes(mapping_bytes)
        elif (tmp_dir / "mapping.yaml").exists():
            mapping_path = tmp_dir / "mapping.yaml"
        elif (tmp_dir / "mapping.json").exists():
            mapping_path = tmp_dir / "mapping.json"

        mapping = _load_mapping(mapping_path) if mapping_path is not None else {}
        table_aliases = mapping.get("tables", {}) if isinstance(mapping.get("tables"), dict) else {}

        missing_tables = [
            t
            for t in REQUIRED_ERP_TABLES
            if not (tmp_dir / Path(str(table_aliases.get(t, f"{t}.csv"))).name).exists()
        ]
        if missing_tables:
            return {
                "ok": False,
                "missing_tables": missing_tables,
                "erp_tables": {},
                "engine_frames": {},
                "rejects": empty_rejects,
                "counts": {},
            }

        try:
            imported = import_folder(tmp_dir, mapping_path=mapping_path)
        except Exception as exc:
            return {
                "ok": False,
                "missing_tables": [],
                "erp_tables": {},
                "engine_frames": {},
                "rejects": empty_rejects,
                "counts": {},
                "error": str(exc),
            }

        counts = {
            str(k): int(v)
            for k, v in imported["report"].get("rows_accepted", {}).items()
        }
        return {
            "ok": True,
            "missing_tables": [],
            "erp_tables": imported["erp_tables"],
            "engine_frames": imported["engine_frames"],
            "rejects": imported["rejects"],
            "counts": counts,
        }


def _complete_slot_assignment(
    base_assign: pd.DataFrame,
    catalog: pd.DataFrame,
    slots: pd.DataFrame,
) -> pd.DataFrame:
    """Ensure every SKU in ``catalog`` has a feasible slot in ``base_assign``."""
    assigned_skus = set(base_assign["sku_id"].astype(str))
    missing_mask = ~catalog["sku_id"].astype(str).isin(assigned_skus)
    if not missing_mask.any():
        return base_assign[["sku_id", "slot_id"]].copy()

    used_slots = set(base_assign["slot_id"].astype(str))
    free_slots = slots[~slots["slot_id"].astype(str).isin(used_slots)].copy()
    extra_rows: list[dict[str, str]] = []
    for row in catalog.loc[missing_mask].itertuples(index=False):
        cand = free_slots[free_slots["is_cold"].astype(bool) == bool(row.is_cold)]
        if bool(row.is_heavy):
            cand = cand[cand["is_ground"].astype(bool)]
        if cand.empty:
            raise ValueError(f"No feasible free slot available for SKU '{row.sku_id}'")
        chosen_slot = str(cand.sort_values("dock_distance").iloc[0]["slot_id"])
        free_slots = free_slots[free_slots["slot_id"].astype(str) != chosen_slot]
        extra_rows.append({"sku_id": str(row.sku_id), "slot_id": chosen_slot})

    return pd.concat(
        [base_assign[["sku_id", "slot_id"]], pd.DataFrame(extra_rows)],
        ignore_index=True,
    )


def run_erp_optimization_pipeline(
    engine_frames: dict[str, pd.DataFrame],
    *,
    dispatch: str = "triage",
    batching: str = "savings",
    routing: str = "nn_2opt",
    loading: str = "triage",
    cross_train_loading: bool = False,
) -> dict[str, Any]:
    """Run paired baseline vs optimised simulation on imported ERP frames and export outputs."""
    slots = engine_frames["warehouse_slots"].copy()
    catalog = engine_frames["sku_catalog"].copy()
    orders = engine_frames["orders"].copy()
    order_lines = engine_frames["order_lines"].copy()
    trucks = engine_frames["trucks"].copy()
    receipts = engine_frames["putaway_receipts"].copy()
    orig_assign = engine_frames["slot_assignment"].copy()

    if "loading_time_h" not in trucks.columns:
        trucks["loading_time_h"] = float(CONFIG.truck.loading_time_mean_h)

    wh_cfg = _infer_warehouse_config(slots)

    if not orders.empty:
        min_day = int(orders["day"].min())
        max_day = int(orders["day"].max())
        span_days = max(1, max_day - min_day + 1)
        if span_days > 14:
            window_start_day = max_day - 6
            eval_days = 7
        else:
            window_start_day = min_day
            eval_days = span_days
        end_day = window_start_day + eval_days
        sim_orders = orders[
            (orders["day"] >= window_start_day) & (orders["day"] < end_day)
        ].copy()
        sim_order_ids = set(sim_orders["order_id"].astype(str))
        sim_lines = order_lines[
            order_lines["order_id"].astype(str).isin(sim_order_ids)
        ].copy()
        sim_receipts = receipts[
            (receipts["day"] >= window_start_day) & (receipts["day"] < end_day)
        ].copy()
    else:
        window_start_day = 0
        eval_days = 1
        sim_orders = orders
        sim_lines = order_lines
        sim_receipts = receipts

    min_order_h = float((sim_orders["created_h"] % 24.0).min()) if not sim_orders.empty else 6.0
    min_truck_h = (
        float((trucks["planned_departure_h"] % 24.0).min()) if not trucks.empty else 10.0
    )
    if (
        min_order_h < CONFIG.simulation.shift_start_hour
        or min_truck_h <= CONFIG.simulation.shift_start_hour
    ):
        shift_start, shift_end = 0.0, 24.0
    else:
        shift_start, shift_end = (
            CONFIG.simulation.shift_start_hour,
            CONFIG.simulation.shift_end_hour,
        )

    sim_cfg = dataclasses.replace(
        CONFIG.simulation,
        training_days=0,
        warmup_days=0,
        evaluation_days=eval_days,
        shift_start_hour=shift_start,
        shift_end_hour=shift_end,
    )
    picking_cfg = dataclasses.replace(
        CONFIG.picking,
        n_pickers=2 if len(sim_orders) <= 30 else CONFIG.picking.n_pickers,
        n_putaway_workers=1 if len(sim_receipts) <= 20 else CONFIG.picking.n_putaway_workers,
    )
    truck_cfg = dataclasses.replace(
        CONFIG.truck,
        n_docks=max(1, min(CONFIG.truck.n_docks, max(1, len(trucks)))),
        staging_capacity_orders=max(
            CONFIG.truck.staging_capacity_orders, len(sim_orders) + 10
        ),
    )

    base_assign = _complete_slot_assignment(orig_assign, catalog, slots)

    # Reconstruct SKU demand and urgency exposure from imported orders & lines.
    if not order_lines.empty and not orders.empty:
        line_meta = order_lines.merge(
            orders[["order_id", "day", "service_level"]],
            on="order_id",
            how="left",
        )
        visits_by_sku = line_meta.groupby("sku_id")["units"].count()
        urgent_by_sku = (
            line_meta[line_meta["service_level"] == "SAME_DAY"]
            .groupby("sku_id")["units"]
            .count()
        )
        forecast_visits = visits_by_sku.reindex(catalog["sku_id"], fill_value=0.0).astype(float)
        denom = forecast_visits.clip(lower=1.0)
        urgency_share = (
            urgent_by_sku.reindex(catalog["sku_id"], fill_value=0.0).astype(float) / denom
        )
    else:
        forecast_visits = pd.Series(1.0, index=catalog["sku_id"])
        urgency_share = pd.Series(0.0, index=catalog["sku_id"])

    new_slotting = urgency_slotting(
        catalog,
        slots,
        forecast_visits=forecast_visits,
        urgency_share=urgency_share,
    )

    merged_assign = new_slotting[["sku_id", "slot_id"]].merge(
        base_assign[["sku_id", "slot_id"]],
        on="sku_id",
        how="left",
        suffixes=("_new", "_orig"),
    )
    n_relocations = int((merged_assign["slot_id_new"] != merged_assign["slot_id_orig"]).sum())

    streams = StochasticStreams.build(
        (sim_cfg.window_days + 2) * 86400.0,
        picking_cfg.n_pickers,
        sim_cfg.seed + 777,
        picking_cfg,
    )

    base_res = run_simulation(
        slots=slots,
        catalog=catalog,
        orders=sim_orders,
        order_lines=sim_lines,
        receipts=sim_receipts,
        truck_schedule=trucks,
        policies=Policies(
            slot_assignment=base_assign,
            dispatch="edd",
            batching="sequential",
            routing="s_shape",
            loading="fifo",
            name="erp_baseline",
        ),
        streams=streams,
        window_start_day=window_start_day,
        sim_cfg=sim_cfg,
        picking_cfg=picking_cfg,
        truck_cfg=truck_cfg,
        warehouse_cfg=wh_cfg,
    )

    logger = EventLogger()
    opt_res = run_simulation(
        slots=slots,
        catalog=catalog,
        orders=sim_orders,
        order_lines=sim_lines,
        receipts=sim_receipts,
        truck_schedule=trucks,
        policies=Policies(
            slot_assignment=new_slotting,
            dispatch=dispatch,
            batching=batching,
            routing=routing,
            loading=loading,
            cross_train_loading=bool(cross_train_loading),
            name="erp_optimised",
        ),
        streams=streams,
        window_start_day=window_start_day,
        event_log=logger,
        sim_cfg=sim_cfg,
        picking_cfg=picking_cfg,
        truck_cfg=truck_cfg,
        warehouse_cfg=wh_cfg,
    )

    events = slice_event_window(
        logger.to_dataframe(),
        float(sim_cfg.measure_start_s),
        float(sim_cfg.measure_end_s),
    )

    docs, _ = build_documents_from_events(
        events,
        orders=sim_orders,
        order_lines=sim_lines,
        receipts=sim_receipts,
        trucks=trucks,
    )

    fixed_bin_assignment = pd.DataFrame(
        {
            "scenario": "optimized",
            "product_id": new_slotting["sku_id"].astype(str),
            "bin_id": new_slotting["slot_id"].astype(str),
        }
    )

    export_tables = {
        "fixed_bin_assignment": fixed_bin_assignment,
        "outbound_delivery_order": docs["outbound_delivery_order"],
        "warehouse_order": docs["warehouse_order"],
        "warehouse_task": docs["warehouse_task"],
        "transport_unit": docs["transport_unit"],
    }

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for table_name, df in export_tables.items():
            zf.writestr(
                f"{table_name}.csv",
                df.to_csv(index=False, lineterminator="\n").encode("utf-8"),
            )
    erp_export_zip_bytes = zip_buf.getvalue()

    layout = build_layout(slots, wh_cfg, truck_cfg)
    bundle = build_replay_bundle(
        events,
        layout,
        {"run_id": "erp_optimized", "scenario": "optimized"},
    )
    replay_html = render_replay_html(bundle)

    return {
        "baseline_summary": base_res.kpis,
        "optimised_summary": opt_res.kpis,
        "new_slotting_df": new_slotting,
        "erp_export_zip_bytes": erp_export_zip_bytes,
        "replay_html": replay_html,
        "n_relocations": n_relocations,
        "replay_kpis": bundle["kpis"],
    }
