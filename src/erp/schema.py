"""ERP / WMS master-data and document schemas (contract Section 6).

Master Data Tables
------------------
storage_type
    Columns: storage_type, role (RACK|STAGING|DOOR|GR_ZONE), description
storage_bin
    Columns: bin_id, storage_type, storage_section (AMBIENT|COLD), aisle, bay,
             side, level, x, y, z, is_ground, capacity_orders
product
    Columns: product_id, category, base_uom (EA), volume_l, weight_kg,
             unit_value, is_cold, is_heavy
fixed_bin_assignment
    Columns: scenario, product_id, bin_id
resource
    Columns: resource_id, resource_type (PICKER|PUTAWAY|LOAD_TEAM),
             shift_start_h, shift_end_h

Document Tables
---------------
inbound_delivery
    Columns: inbound_id, product_id, qty, arrival_h, status, wo_id
transport_unit
    Columns: tu_id, planned_departure_h, planned_arrival_h, actual_arrival_h,
             delay_h, loading_time_h, capacity_orders, door_bin_id, status
wave
    Columns: wave_id, tu_id, planned_departure_h, status
outbound_delivery_order
    Columns: odo_id, created_h, service_level, n_lines, total_units,
             promised_tu_id, actual_tu_id, deadline_h, status, miss_cause
odo_item
    Columns: odo_id, item_no, product_id, qty
warehouse_order
    Columns: wo_id, wo_type (PICK|PUTAWAY|LOAD), resource_id, tu_id,
             inbound_id, status, started_s, finished_s, distance_m
warehouse_task
    Columns: wt_id, wo_id, movement_type (GR|PUTAWAY|PICK|LOAD|GI),
             product_id, qty, src_bin_id, dst_bin_id, odo_id, inbound_id,
             tu_id, status, confirmed_s, derived
"""

from __future__ import annotations

from typing import Sequence

__all__ = [
    "MASTER_TABLES",
    "DOCUMENT_TABLES",
    "STORAGE_ROLES",
    "RESOURCE_TYPES",
    "WO_TYPES",
    "MOVEMENT_TYPES",
    "STATUS_FLOWS",
    "validate_status_sequence",
]

STORAGE_ROLES: tuple[str, ...] = ("RACK", "STAGING", "DOOR", "GR_ZONE")
RESOURCE_TYPES: tuple[str, ...] = ("PICKER", "PUTAWAY", "LOAD_TEAM")
WO_TYPES: tuple[str, ...] = ("PICK", "PUTAWAY", "LOAD")
MOVEMENT_TYPES: tuple[str, ...] = ("GR", "PUTAWAY", "PICK", "LOAD", "GI")

MASTER_TABLES: dict[str, tuple[str, ...]] = {
    "storage_type": ("storage_type", "role", "description"),
    "storage_bin": (
        "bin_id", "storage_type", "storage_section", "aisle", "bay", "side",
        "level", "x", "y", "z", "is_ground", "capacity_orders",
    ),
    "product": (
        "product_id", "category", "base_uom", "volume_l", "weight_kg",
        "unit_value", "is_cold", "is_heavy",
    ),
    "fixed_bin_assignment": ("scenario", "product_id", "bin_id"),
    "resource": ("resource_id", "resource_type", "shift_start_h", "shift_end_h"),
}

DOCUMENT_TABLES: dict[str, tuple[str, ...]] = {
    "inbound_delivery": ("inbound_id", "product_id", "qty", "arrival_h", "status", "wo_id"),
    "transport_unit": (
        "tu_id", "planned_departure_h", "planned_arrival_h", "actual_arrival_h",
        "delay_h", "loading_time_h", "capacity_orders", "door_bin_id", "status",
    ),
    "wave": ("wave_id", "tu_id", "planned_departure_h", "status"),
    "outbound_delivery_order": (
        "odo_id", "created_h", "service_level", "n_lines", "total_units",
        "promised_tu_id", "actual_tu_id", "deadline_h", "status", "miss_cause",
    ),
    "odo_item": ("odo_id", "item_no", "product_id", "qty"),
    "warehouse_order": (
        "wo_id", "wo_type", "resource_id", "tu_id", "inbound_id",
        "status", "started_s", "finished_s", "distance_m",
    ),
    "warehouse_task": (
        "wt_id", "wo_id", "movement_type", "product_id", "qty",
        "src_bin_id", "dst_bin_id", "odo_id", "inbound_id", "tu_id",
        "status", "confirmed_s", "derived",
    ),
}

STATUS_FLOWS: dict[str, tuple[str, ...]] = {
    "inbound_delivery": ("RECEIVED", "IN_PUTAWAY", "PUTAWAY_DONE"),
    "transport_unit": ("PLANNED", "ARRIVED", "AT_DOOR", "LOADING", "DEPARTED"),
    "wave": ("CREATED", "RELEASED", "COMPLETED"),
    "outbound_delivery_order": (
        "CREATED", "RELEASED", "IN_PICKING", "STAGED", "LOADED", "GOODS_ISSUED",
    ),
    "warehouse_order": ("OPEN", "IN_PROCESS", "CONFIRMED"),
    "warehouse_task": ("OPEN", "CONFIRMED"),
}


def validate_status_sequence(doc_type: str, statuses: Sequence[str]) -> list[str]:
    """Check that ``statuses`` form a valid non-decreasing prefix of the flow for ``doc_type``."""
    flow = STATUS_FLOWS.get(doc_type)
    if flow is None:
        return [f"unknown document type: {doc_type}"]
    if not statuses:
        return [f"{doc_type}: empty status sequence"]

    rank = {s: i for i, s in enumerate(flow)}
    problems: list[str] = []
    prev_idx = -1
    for st in statuses:
        if st not in rank:
            problems.append(f"{doc_type}: unknown status '{st}'")
            continue
        idx = rank[st]
        if idx < prev_idx:
            problems.append(f"{doc_type}: status regressed from '{flow[prev_idx]}' to '{st}'")
        prev_idx = idx
    if statuses[0] != flow[0]:
        problems.append(f"{doc_type}: sequence must start at '{flow[0]}', got '{statuses[0]}'")
    return problems
