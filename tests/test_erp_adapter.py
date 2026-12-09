"""Tests for Package G ERP adapter (round-trip and positional truck_idx)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.erp.adapter import from_generated, to_engine_frames

FIXTURE = Path(__file__).parent / "fixtures" / "replay_mini"


def _load_fixture_tables() -> tuple[dict[str, pd.DataFrame], dict]:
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
    return tables, layout


def test_round_trip_from_generated_to_engine_frames_reproduces_fixture():
    tables, layout = _load_fixture_tables()
    erp = from_generated(tables, layout, scenario="fixture")

    # Doors, staging and receiving must appear in storage_bin alongside RACK bins.
    roles = set(erp["storage_bin"]["storage_type"])
    assert {"RACK", "DOOR", "STAGING", "GR_ZONE"} <= roles

    round_trip = to_engine_frames(erp, scenario="fixture")
    for key in (
        "warehouse_slots",
        "sku_catalog",
        "slot_assignment",
        "trucks",
        "orders",
        "order_lines",
        "putaway_receipts",
    ):
        left = tables[key].sort_values(tables[key].columns[0]).reset_index(drop=True)
        right = (
            round_trip[key][left.columns]
            .sort_values(left.columns[0])
            .reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(left, right, check_dtype=False)


def test_to_engine_frames_recomputes_positional_truck_idx():
    tables, layout = _load_fixture_tables()
    erp = from_generated(tables, layout, scenario="fixture")

    # Reverse truck row order; truck_idx must follow the new row order (0 = TRK0002, 1 = TRK0001).
    erp["transport_unit"] = erp["transport_unit"].iloc[::-1].reset_index(drop=True)
    rebuilt = to_engine_frames(erp, scenario="fixture")

    idx_map = dict(zip(rebuilt["trucks"]["truck_id"], range(len(rebuilt["trucks"]))))
    assert idx_map == {"TRK0002": 0, "TRK0001": 1}
    assert (rebuilt["orders"]["truck_idx"] == rebuilt["orders"]["truck_id"].map(idx_map)).all()


def test_to_engine_frames_rejects_unknown_promised_truck():
    tables, layout = _load_fixture_tables()
    erp = from_generated(tables, layout, scenario="fixture")
    erp["outbound_delivery_order"].loc[0, "promised_tu_id"] = "TRK9999"

    with pytest.raises(ValueError, match="TRK9999"):
        to_engine_frames(erp, scenario="fixture")
