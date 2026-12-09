"""Tests for Package G ERP document derivation and status flows."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.erp.documents import build_documents_from_events
from src.erp.schema import validate_status_sequence
from src.replay.events import read_events

FIXTURE = Path(__file__).parent / "fixtures" / "replay_mini"


def test_documents_from_fixture_match_expected_summary():
    events = read_events(FIXTURE / "events.jsonl")
    summary = json.loads((FIXTURE / "expected_summary.json").read_text(encoding="utf-8"))

    orders = pd.read_csv(FIXTURE / "orders.csv")
    order_lines = pd.read_csv(FIXTURE / "order_lines.csv")
    receipts = pd.read_csv(FIXTURE / "putaway_receipts.csv")
    trucks = pd.read_csv(FIXTURE / "trucks.csv")

    docs, histories = build_documents_from_events(
        events,
        orders=orders,
        order_lines=order_lines,
        receipts=receipts,
        trucks=trucks,
    )

    odos = docs["outbound_delivery_order"].set_index("odo_id")
    shipped = odos[odos["status"] == "GOODS_ISSUED"]
    assert len(shipped) == len(summary["shipped"])
    assert shipped["actual_tu_id"].to_dict() == summary["shipped"]

    # ORD0007 missed TRK0001 (PICKING), kept promised_tu_id=TRK0001, shipped on TRK0002.
    assert odos.loc["ORD0007", "miss_cause"] == "PICKING"
    assert odos.loc["ORD0007", "promised_tu_id"] == "TRK0001"
    assert odos.loc["ORD0007", "actual_tu_id"] == "TRK0002"

    # ORD0009 missed TRK0002 with no later truck to roll to.
    never = odos[odos["status"] != "GOODS_ISSUED"].index.tolist()
    assert never == summary["never_shipped"]
    assert odos.loc["ORD0009", "miss_cause"] == "PICKING"
    assert pd.isna(odos.loc["ORD0009", "actual_tu_id"])

    # Derived LOAD warehouse orders and all 5 movement types exist.
    wos = docs["warehouse_order"]
    assert set(wos["wo_type"]) == {"PICK", "PUTAWAY", "LOAD"}
    assert set(docs["warehouse_task"]["movement_type"]) == {"GR", "PUTAWAY", "PICK", "LOAD", "GI"}

    # Every single document's status progression follows contract Section 6.3.
    for doc_type, by_id in histories.items():
        for doc_id, seq in by_id.items():
            problems = validate_status_sequence(doc_type, seq)
            assert problems == [], f"{doc_type} {doc_id}: {problems}"
