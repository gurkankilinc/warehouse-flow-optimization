"""Tests for Package G ERP CSV import/export, mapping, rejects, and E->F->G integration."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import CONFIG
from src.calibration.fit_parameters import fallback_params
from src.erp.adapter import from_generated
from src.erp.documents import build_documents_from_events
from src.erp.io import export_erp_tables, import_folder
from src.erp.schema import validate_status_sequence
from src.policies.slotting import abc_slotting
from src.replay.events import EventLogger, slice_event_window
from src.replay.export import build_replay_bundle, export_replay_html
from src.replay.layout import build_layout
from src.simulation.catalog import build_catalog
from src.simulation.engine import Policies, StochasticStreams, run_simulation
from src.simulation.orders import generate_demand_and_orders
from src.simulation.trucks import build_truck_schedule
from src.simulation.warehouse import build_slots

FIXTURE = Path(__file__).parent / "fixtures" / "replay_mini"


def test_import_with_mapping_and_dirty_rows_writes_rejects(tmp_path):
    names = (
        "sku_catalog",
        "warehouse_slots",
        "orders",
        "order_lines",
        "putaway_receipts",
        "trucks",
        "slot_assignment",
    )
    tables = {n: pd.read_csv(FIXTURE / f"{n}.csv") for n in names}
    layout = json.loads((FIXTURE / "layout.json").read_text(encoding="utf-8"))
    erp = from_generated(tables, layout, scenario="fixture")

    in_dir = tmp_path / "erp_in"
    out_dir = tmp_path / "erp_out"
    export_erp_tables(erp, in_dir)

    # Rename product_id -> material_code in product.csv and inject dirty rows.
    prod = pd.read_csv(in_dir / "product.csv").rename(columns={"product_id": "material_code"})
    prod.to_csv(in_dir / "items_master.csv", index=False)
    (in_dir / "product.csv").unlink()

    items = pd.read_csv(in_dir / "odo_item.csv")
    dirty_item = pd.DataFrame(
        [
            {"odo_id": "ORD0001", "item_no": 99, "product_id": "SKU_UNKNOWN", "qty": 3},
            {"odo_id": "ORD0001", "item_no": 100, "product_id": "SKU0001", "qty": -2},
        ]
    )
    pd.concat([items, dirty_item], ignore_index=True).to_csv(in_dir / "odo_item.csv", index=False)

    mapping_path = tmp_path / "mapping.yaml"
    mapping_path.write_text(
        "tables:\n"
        "  product: items_master.csv\n"
        "columns:\n"
        "  product:\n"
        "    material_code: product_id\n",
        encoding="utf-8",
    )

    result = import_folder(in_dir, mapping_path=mapping_path, out_dir=out_dir, scenario="fixture")
    assert result["report"]["n_rejected"] == 2
    assert (out_dir / "rejects.csv").exists()
    assert (out_dir / "validation_report.json").exists()

    rejects = pd.read_csv(out_dir / "rejects.csv")
    assert len(rejects) == 2
    assert any("unknown product_id" in r for r in rejects["reason"])
    assert any("qty must be > 0" in r for r in rejects["reason"])
    assert len(result["engine_frames"]["order_lines"]) == len(items)


def test_end_to_end_e_f_g_pipeline_from_simulation(tmp_path):
    wh = dataclasses.replace(CONFIG.warehouse, n_aisles=4, bays_per_aisle=6, levels=2, cold_zone_aisles=(0,))
    cat_cfg = dataclasses.replace(CONFIG.catalog, n_skus=40)
    dem_cfg = dataclasses.replace(CONFIG.demand, history_days=30, base_orders_per_day=20.0)
    sim_cfg = dataclasses.replace(CONFIG.simulation, training_days=4, warmup_days=1, evaluation_days=4)
    pick_cfg = dataclasses.replace(CONFIG.picking, n_pickers=2, n_putaway_workers=1)

    rng = np.random.default_rng(5)
    cal = fallback_params()
    slots = build_slots(wh)
    catalog = build_catalog(cal, rng, cat_cfg, dem_cfg)
    gen = generate_demand_and_orders(catalog, cal, rng, demand_cfg=dem_cfg, sim_cfg=sim_cfg)
    trucks = build_truck_schedule(dem_cfg.history_days + 3, rng)
    assign = abc_slotting(catalog, slots, gen.daily_demand)

    logger = EventLogger()
    run_simulation(
        slots=slots,
        catalog=catalog,
        orders=gen.orders,
        order_lines=gen.order_lines,
        receipts=gen.receipts,
        truck_schedule=trucks,
        policies=Policies(slot_assignment=assign, dispatch="triage", batching="savings", routing="nn_2opt", loading="triage"),
        streams=StochasticStreams.build((sim_cfg.window_days + 2) * 86400.0, pick_cfg.n_pickers, 17, pick_cfg),
        window_start_day=gen.window_start_day,
        event_log=logger,
        sim_cfg=sim_cfg,
        picking_cfg=pick_cfg,
        warehouse_cfg=wh,
    )

    layout = build_layout(slots, wh, CONFIG.truck)
    events = slice_event_window(logger.to_dataframe(), float(sim_cfg.measure_start_s), float(sim_cfg.measure_end_s))

    # F: 3D bundle + offline HTML
    bundle = build_replay_bundle(events, layout, {"run_id": "e2e", "scenario": "optimized"})
    html_file = export_replay_html(bundle, tmp_path / "replay.html")
    assert html_file.exists() and html_file.stat().st_size > 1000

    # G: ERP documents & status histories
    docs, histories = build_documents_from_events(
        events,
        orders=gen.orders,
        order_lines=gen.order_lines,
        receipts=gen.receipts,
        trucks=trucks,
    )
    assert not docs["outbound_delivery_order"].empty
    assert not docs["warehouse_task"].empty
    for doc_type, by_id in histories.items():
        for doc_id, seq in by_id.items():
            assert validate_status_sequence(doc_type, seq) == []
