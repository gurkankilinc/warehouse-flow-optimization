"""The replay/ERP contract, checked against its own example.

Two things are tested here. First, that the ``replay_mini`` fixture honours the
contract and is internally consistent -- every consumer develops against it, so
a flaw in it would be copied three times. Second, that the validator is not
vacuous: each structural rule is broken on purpose and must be reported.

The fixture is a hand-scheduled example, not a simulation run; nothing here
says anything about warehouse performance.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.replay.contract import (
    EVENT_COLUMNS,
    EVENT_TYPES,
    validate_events,
    validate_layout,
)

FIXTURE = Path(__file__).parent / "fixtures" / "replay_mini"


@pytest.fixture(scope="module")
def layout() -> dict:
    return json.loads((FIXTURE / "layout.json").read_text(encoding="utf-8"))


@pytest.fixture()
def events() -> pd.DataFrame:
    df = pd.read_json(FIXTURE / "events.jsonl", lines=True, dtype=False)
    df["qty"] = df["qty"].astype("Int64")
    return df[list(EVENT_COLUMNS)]


def _csv(name: str) -> pd.DataFrame:
    return pd.read_csv(FIXTURE / f"{name}.csv")


# -- the fixture honours the contract ----------------------------------------

def test_fixture_layout_is_valid(layout):
    assert validate_layout(layout) == []


def test_fixture_events_are_valid(events, layout):
    assert validate_events(events, layout) == []


def test_fixture_exercises_every_event_type(events):
    assert set(events["type"]) == set(EVENT_TYPES)


def test_fixture_tables_are_referentially_consistent(layout):
    catalog, slots = _csv("sku_catalog"), _csv("warehouse_slots")
    orders, lines = _csv("orders"), _csv("order_lines")
    trucks, receipts, assign = _csv("trucks"), _csv("putaway_receipts"), _csv("slot_assignment")

    assert set(lines["sku_id"]) <= set(catalog["sku_id"])
    assert set(receipts["sku_id"]) <= set(catalog["sku_id"])
    assert set(lines["order_id"]) == set(orders["order_id"])
    assert set(orders["truck_id"]) <= set(trucks["truck_id"])
    assert set(assign["sku_id"]) == set(catalog["sku_id"])
    assert set(assign["slot_id"]) <= set(slots["slot_id"])
    assert assign["slot_id"].is_unique
    # truck_idx is positional in the engine; it must match the row order.
    idx = dict(zip(trucks["truck_id"], range(len(trucks))))
    assert (orders["truck_idx"] == orders["truck_id"].map(idx)).all()
    # The layout is the same warehouse as the slot table.
    assert {b["bin_id"] for b in layout["bins"]} == set(slots["slot_id"])


def test_every_staged_order_was_picked_in_full(events):
    lines = _csv("order_lines")
    picks = events[(events["type"] == "TASK_CONFIRMED") & (events["wo_type"] == "PICK")]
    picked = picks.groupby(["order_id", "product_id"])["qty"].sum()
    ordered = lines.groupby(["order_id", "sku_id"])["units"].sum()
    staged = set(events.loc[events["type"] == "ORDER_STAGED", "order_id"])
    assert staged == set(lines["order_id"])
    assert picked.to_dict() == ordered.to_dict()


def test_picks_come_from_the_assigned_bin(events):
    assign = dict(_csv("slot_assignment").itertuples(index=False, name=None))
    picks = events[(events["type"] == "TASK_CONFIRMED") & (events["wo_type"] == "PICK")]
    assert (picks["bin_id"] == picks["product_id"].map(assign)).all()


def test_fixture_contains_the_exceptions_it_promises(events):
    summary = json.loads((FIXTURE / "expected_summary.json").read_text(encoding="utf-8"))
    assert summary["n_events"] == len(events)
    assert summary["events_by_type"] == events["type"].value_counts().sort_index().to_dict()
    shipped = dict(events.loc[events["type"] == "ORDER_SHIPPED", ["order_id", "tu_id"]]
                   .itertuples(index=False, name=None))
    assert shipped == summary["shipped"]
    assert shipped["ORD0007"] == "TRK0002"          # missed TRK0001, rolled over
    assert summary["never_shipped"] == ["ORD0009"]  # no later truck to roll to
    starts = events[(events["type"] == "WO_STARTED") & (events["wo_type"] == "PICK")]
    batch_sizes = starts["extra"].map(lambda e: len(json.loads(e)["orders"]))
    assert batch_sizes.max() == 2                   # at least one batched tour


def test_mid_cross_aisle_falls_inside_the_rack_run(layout):
    """The known geometry flaw of the model is present, so the viewer must handle it."""
    mid = layout["cross_aisles"][1]["y"]
    ys = sorted({b["y"] for b in layout["bins"]})
    assert ys[0] < mid < ys[-1]
    assert mid not in ys


# -- the validator is not vacuous ----------------------------------------------

def test_validator_reports_time_going_backwards(events, layout):
    events.loc[10, "t_s"] = events.loc[9, "t_s"] - 1.0
    assert any("non-decreasing" in p for p in validate_events(events, layout))


def test_validator_reports_unknown_bin(events, layout):
    i = events.index[events["type"] == "TASK_CONFIRMED"][0]
    events.loc[i, "bin_id"] = "A99-B99-L-L0"
    assert any("not in layout" in p for p in validate_events(events, layout))


def test_validator_reports_unfinished_warehouse_order(events, layout):
    i = events.index[events["type"] == "WO_FINISHED"][0]
    broken = events.drop(index=i).reset_index(drop=True)
    broken["seq"] = range(len(broken))
    assert any("exactly one WO_STARTED" in p for p in validate_events(broken, layout))


def test_validator_reports_missing_required_field(events, layout):
    i = events.index[events["type"] == "ORDER_SHIPPED"][0]
    events.loc[i, "tu_id"] = None
    assert any("ORDER_SHIPPED" in p and "tu_id" in p for p in validate_events(events, layout))


def test_validator_reports_unknown_event_type(events, layout):
    events.loc[0, "type"] = "ORDER_TELEPORTED"
    assert any("unknown event types" in p for p in validate_events(events, layout))


def test_validator_reports_shipping_before_staging(events, layout):
    order = "ORD0001"
    staged = events.index[(events["type"] == "ORDER_STAGED") & (events["order_id"] == order)][0]
    shipped = events.index[(events["type"] == "ORDER_SHIPPED") & (events["order_id"] == order)][0]
    cols = [c for c in events.columns if c not in ("seq", "t_s")]
    a, b = events.loc[staged, cols].copy(), events.loc[shipped, cols].copy()
    events.loc[staged, cols], events.loc[shipped, cols] = b, a
    assert any(order in p and "out of order" in p for p in validate_events(events, layout))


def test_validator_reports_bad_miss_cause(events, layout):
    i = events.index[events["type"] == "ORDER_MISSED"][0]
    events.loc[i, "extra"] = json.dumps({"cause": "WEATHER", "new_tu_id": None})
    assert any("extra.cause" in p for p in validate_events(events, layout))


def test_validator_reports_layout_with_wrong_bin_count(layout):
    broken = dict(layout, bins=layout["bins"][:-1])
    assert any("expected" in p for p in validate_layout(broken))
