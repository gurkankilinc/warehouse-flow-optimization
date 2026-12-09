"""Derive ERP / WMS documents and status histories from a simulation event log."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from src.erp.schema import DOCUMENT_TABLES

__all__ = ["build_documents_from_events"]


def _record_status(
    hist: dict[str, dict[str, list[str]]],
    doc_type: str,
    doc_id: str,
    status: str,
) -> None:
    seq = hist.setdefault(doc_type, {}).setdefault(doc_id, [])
    if not seq or seq[-1] != status:
        seq.append(status)


def build_documents_from_events(
    events: pd.DataFrame,
    *,
    orders: pd.DataFrame | None = None,
    order_lines: pd.DataFrame | None = None,
    receipts: pd.DataFrame | None = None,
    trucks: pd.DataFrame | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, list[str]]]]:
    """Replay ``events`` in ``seq`` order and build all 7 ERP document tables.

    Returns ``(documents, status_histories)``.
    """
    ordered = events.sort_values("seq").reset_index(drop=True)
    histories: dict[str, dict[str, list[str]]] = {}

    tu_meta = (
        trucks.set_index("truck_id").to_dict("index")
        if trucks is not None and not trucks.empty
        else {}
    )
    ord_meta = (
        orders.set_index("order_id").to_dict("index")
        if orders is not None and not orders.empty
        else {}
    )
    rcpt_meta = (
        receipts.set_index("receipt_id").to_dict("index")
        if receipts is not None and not receipts.empty
        else {}
    )

    inbounds: dict[str, dict[str, Any]] = {}
    tus: dict[str, dict[str, Any]] = {}
    waves: dict[str, dict[str, Any]] = {}
    odos: dict[str, dict[str, Any]] = {}
    wos: dict[str, dict[str, Any]] = {}
    tasks: list[dict[str, Any]] = []
    load_wo_by_tu: dict[str, str] = {}

    # Seed initial states if reference tables were supplied.
    for tu_id, m in tu_meta.items():
        tid = str(tu_id)
        tus[tid] = {
            "tu_id": tid,
            "planned_departure_h": float(m.get("planned_departure_h", 0.0)),
            "planned_arrival_h": float(m.get("planned_arrival_h", 0.0)),
            "actual_arrival_h": float(m.get("actual_arrival_h", 0.0)),
            "delay_h": float(m.get("delay_h", 0.0)),
            "loading_time_h": float(m.get("loading_time_h", 0.0)),
            "capacity_orders": int(m.get("capacity_orders", 0)),
            "door_bin_id": None,
            "status": "PLANNED",
        }
        _record_status(histories, "transport_unit", tid, "PLANNED")
        wid = f"WV-{tid}"
        waves[wid] = {
            "wave_id": wid,
            "tu_id": tid,
            "planned_departure_h": float(m.get("planned_departure_h", 0.0)),
            "status": "CREATED",
        }
        _record_status(histories, "wave", wid, "CREATED")

    for inb_id, m in rcpt_meta.items():
        iid = str(inb_id)
        inbounds[iid] = {
            "inbound_id": iid,
            "product_id": str(m["sku_id"]),
            "qty": int(m["units"]),
            "arrival_h": float(m["arrival_h"]),
            "status": "RECEIVED",
            "wo_id": None,
        }
        _record_status(histories, "inbound_delivery", iid, "RECEIVED")
        tasks.append(
            {
                "wt_id": f"GR-{iid}",
                "wo_id": None,
                "movement_type": "GR",
                "product_id": str(m["sku_id"]),
                "qty": int(m["units"]),
                "src_bin_id": None,
                "dst_bin_id": "GR-ZONE",
                "odo_id": None,
                "inbound_id": iid,
                "tu_id": None,
                "status": "CONFIRMED",
                "confirmed_s": round(float(m["arrival_h"]) * 3600.0, 3),
                "derived": False,
            }
        )
        _record_status(histories, "warehouse_task", f"GR-{iid}", "OPEN")
        _record_status(histories, "warehouse_task", f"GR-{iid}", "CONFIRMED")

    # Track item quantities per order for derived LOAD / GI tasks.
    items_by_odo: dict[str, list[tuple[str, int]]] = {}
    if order_lines is not None and not order_lines.empty:
        for oid, grp in order_lines.groupby("order_id", sort=False):
            items_by_odo[str(oid)] = [
                (str(r.sku_id), int(r.units)) for r in grp.itertuples(index=False)
            ]

    def _ensure_tu(tid: str) -> dict[str, Any]:
        if tid not in tus:
            tus[tid] = {
                "tu_id": tid,
                "planned_departure_h": 0.0,
                "planned_arrival_h": 0.0,
                "actual_arrival_h": 0.0,
                "delay_h": 0.0,
                "loading_time_h": 0.0,
                "capacity_orders": 0,
                "door_bin_id": None,
                "status": "PLANNED",
            }
            _record_status(histories, "transport_unit", tid, "PLANNED")
        wid = f"WV-{tid}"
        if wid not in waves:
            waves[wid] = {
                "wave_id": wid,
                "tu_id": tid,
                "planned_departure_h": tus[tid]["planned_departure_h"],
                "status": "CREATED",
            }
            _record_status(histories, "wave", wid, "CREATED")
        return tus[tid]

    load_task_seq = 0
    gi_task_seq = 0

    for row in ordered.itertuples(index=False):
        etype = str(row.type)
        t_s = float(row.t_s)
        extra = json.loads(row.extra) if isinstance(row.extra, str) and row.extra else {}

        if etype == "ORDER_CREATED":
            oid = str(row.order_id)
            tid = str(row.tu_id)
            _ensure_tu(tid)
            m = ord_meta.get(oid, {})
            odos[oid] = {
                "odo_id": oid,
                "created_h": float(m.get("created_h", t_s / 3600.0)),
                "service_level": str(m.get("service_level", "STANDARD")),
                "n_lines": int(m.get("n_lines", len(items_by_odo.get(oid, [])))),
                "total_units": int(m.get("total_units", sum(q for _, q in items_by_odo.get(oid, [])))),
                "promised_tu_id": tid,
                "actual_tu_id": tid,
                "deadline_h": float(m.get("deadline_h", 0.0)),
                "status": "CREATED",
                "miss_cause": None,
            }
            _record_status(histories, "outbound_delivery_order", oid, "CREATED")

        elif etype == "ORDER_RELEASED":
            oid = str(row.order_id)
            if oid in odos:
                odos[oid]["status"] = "RELEASED"
                _record_status(histories, "outbound_delivery_order", oid, "RELEASED")
                tid = odos[oid]["promised_tu_id"]
                wid = f"WV-{tid}"
                if wid in waves and waves[wid]["status"] == "CREATED":
                    waves[wid]["status"] = "RELEASED"
                    _record_status(histories, "wave", wid, "RELEASED")

        elif etype == "WO_STARTED":
            wo_id = str(row.wo_id)
            wo_type = str(row.wo_type)
            inb_id = str(row.inbound_id) if isinstance(row.inbound_id, str) and row.inbound_id else None
            wos[wo_id] = {
                "wo_id": wo_id,
                "wo_type": wo_type,
                "resource_id": str(row.actor_id),
                "tu_id": None,
                "inbound_id": inb_id,
                "status": "IN_PROCESS",
                "started_s": t_s,
                "finished_s": None,
                "distance_m": extra.get("distance_m"),
            }
            _record_status(histories, "warehouse_order", wo_id, "OPEN")
            _record_status(histories, "warehouse_order", wo_id, "IN_PROCESS")
            if wo_type == "PUTAWAY" and inb_id and inb_id in inbounds:
                inbounds[inb_id]["status"] = "IN_PUTAWAY"
                inbounds[inb_id]["wo_id"] = wo_id
                _record_status(histories, "inbound_delivery", inb_id, "IN_PUTAWAY")

        elif etype == "TASK_CONFIRMED":
            wt_id = str(row.wt_id)
            wo_type = str(row.wo_type)
            oid = str(row.order_id) if isinstance(row.order_id, str) and row.order_id else None
            inb_id = str(row.inbound_id) if isinstance(row.inbound_id, str) and row.inbound_id else None
            tasks.append(
                {
                    "wt_id": wt_id,
                    "wo_id": str(row.wo_id),
                    "movement_type": wo_type,
                    "product_id": str(row.product_id),
                    "qty": int(row.qty),
                    "src_bin_id": str(row.bin_id),
                    "dst_bin_id": str(row.dst_bin_id),
                    "odo_id": oid,
                    "inbound_id": inb_id,
                    "tu_id": None,
                    "status": "CONFIRMED",
                    "confirmed_s": t_s,
                    "derived": bool(row.derived),
                }
            )
            _record_status(histories, "warehouse_task", wt_id, "OPEN")
            _record_status(histories, "warehouse_task", wt_id, "CONFIRMED")
            if wo_type == "PICK" and oid and oid in odos:
                if odos[oid]["status"] in ("CREATED", "RELEASED"):
                    odos[oid]["status"] = "IN_PICKING"
                    _record_status(histories, "outbound_delivery_order", oid, "IN_PICKING")

        elif etype == "WO_FINISHED":
            wo_id = str(row.wo_id)
            if wo_id in wos:
                wos[wo_id]["status"] = "CONFIRMED"
                wos[wo_id]["finished_s"] = t_s
                _record_status(histories, "warehouse_order", wo_id, "CONFIRMED")
                inb_id = wos[wo_id]["inbound_id"]
                if wos[wo_id]["wo_type"] == "PUTAWAY" and inb_id and inb_id in inbounds:
                    inbounds[inb_id]["status"] = "PUTAWAY_DONE"
                    _record_status(histories, "inbound_delivery", inb_id, "PUTAWAY_DONE")

        elif etype == "ORDER_STAGED":
            oid = str(row.order_id)
            if oid in odos:
                odos[oid]["status"] = "STAGED"
                _record_status(histories, "outbound_delivery_order", oid, "STAGED")

        elif etype == "TU_ARRIVED":
            tid = str(row.tu_id)
            tu = _ensure_tu(tid)
            tu["status"] = "ARRIVED"
            _record_status(histories, "transport_unit", tid, "ARRIVED")

        elif etype == "TU_DOCKED":
            tid = str(row.tu_id)
            tu = _ensure_tu(tid)
            tu["door_bin_id"] = str(row.bin_id)
            tu["status"] = "AT_DOOR"
            _record_status(histories, "transport_unit", tid, "AT_DOOR")

        elif etype == "LOADING_STARTED":
            tid = str(row.tu_id)
            tu = _ensure_tu(tid)
            tu["status"] = "LOADING"
            _record_status(histories, "transport_unit", tid, "LOADING")
            load_wo_id = f"LD-{tid}"
            load_wo_by_tu[tid] = load_wo_id
            wos[load_wo_id] = {
                "wo_id": load_wo_id,
                "wo_type": "LOAD",
                "resource_id": str(row.actor_id),
                "tu_id": tid,
                "inbound_id": None,
                "status": "IN_PROCESS",
                "started_s": t_s,
                "finished_s": None,
                "distance_m": None,
            }
            _record_status(histories, "warehouse_order", load_wo_id, "OPEN")
            _record_status(histories, "warehouse_order", load_wo_id, "IN_PROCESS")

        elif etype == "ORDER_LOADED":
            oid = str(row.order_id)
            tid = str(row.tu_id)
            if oid in odos:
                odos[oid]["status"] = "LOADED"
                odos[oid]["actual_tu_id"] = tid
                _record_status(histories, "outbound_delivery_order", oid, "LOADED")
            load_wo_id = load_wo_by_tu.get(tid, f"LD-{tid}")
            door_bin = tus.get(tid, {}).get("door_bin_id")
            for sku, qty in items_by_odo.get(oid, [(None, 0)]):
                load_task_seq += 1
                wt_id = f"{load_wo_id}-{load_task_seq:03d}"
                tasks.append(
                    {
                        "wt_id": wt_id,
                        "wo_id": load_wo_id,
                        "movement_type": "LOAD",
                        "product_id": sku,
                        "qty": int(qty),
                        "src_bin_id": "STAGE-01",
                        "dst_bin_id": door_bin,
                        "odo_id": oid,
                        "inbound_id": None,
                        "tu_id": tid,
                        "status": "CONFIRMED",
                        "confirmed_s": t_s,
                        "derived": False,
                    }
                )
                _record_status(histories, "warehouse_task", wt_id, "OPEN")
                _record_status(histories, "warehouse_task", wt_id, "CONFIRMED")

        elif etype == "TU_DEPARTED":
            tid = str(row.tu_id)
            tu = _ensure_tu(tid)
            tu["status"] = "DEPARTED"
            _record_status(histories, "transport_unit", tid, "DEPARTED")
            wid = f"WV-{tid}"
            if wid in waves:
                waves[wid]["status"] = "COMPLETED"
                _record_status(histories, "wave", wid, "COMPLETED")
            load_wo_id = load_wo_by_tu.get(tid)
            if load_wo_id and load_wo_id in wos:
                wos[load_wo_id]["status"] = "CONFIRMED"
                wos[load_wo_id]["finished_s"] = t_s
                _record_status(histories, "warehouse_order", load_wo_id, "CONFIRMED")

        elif etype == "ORDER_SHIPPED":
            oid = str(row.order_id)
            tid = str(row.tu_id)
            if oid in odos:
                odos[oid]["status"] = "GOODS_ISSUED"
                odos[oid]["actual_tu_id"] = tid
                _record_status(histories, "outbound_delivery_order", oid, "GOODS_ISSUED")
            door_bin = tus.get(tid, {}).get("door_bin_id")
            for sku, qty in items_by_odo.get(oid, [(None, 0)]):
                gi_task_seq += 1
                wt_id = f"GI-{tid}-{gi_task_seq:03d}"
                tasks.append(
                    {
                        "wt_id": wt_id,
                        "wo_id": None,
                        "movement_type": "GI",
                        "product_id": sku,
                        "qty": int(qty),
                        "src_bin_id": door_bin,
                        "dst_bin_id": None,
                        "odo_id": oid,
                        "inbound_id": None,
                        "tu_id": tid,
                        "status": "CONFIRMED",
                        "confirmed_s": t_s,
                        "derived": False,
                    }
                )
                _record_status(histories, "warehouse_task", wt_id, "OPEN")
                _record_status(histories, "warehouse_task", wt_id, "CONFIRMED")

        elif etype == "ORDER_MISSED":
            oid = str(row.order_id)
            if oid in odos:
                # Contract Section 6.3: keep current status, record miss_cause,
                # keep promised_tu_id, and roll actual_tu_id to new_tu_id.
                if not odos[oid]["miss_cause"]:
                    odos[oid]["miss_cause"] = extra.get("cause")
                odos[oid]["actual_tu_id"] = extra.get("new_tu_id")

    odo_item_rows: list[dict[str, Any]] = []
    for oid, lines in items_by_odo.items():
        for item_no, (sku, qty) in enumerate(lines, start=1):
            odo_item_rows.append(
                {"odo_id": oid, "item_no": item_no, "product_id": sku, "qty": qty}
            )

    docs = {
        "inbound_delivery": pd.DataFrame(
            list(inbounds.values()), columns=list(DOCUMENT_TABLES["inbound_delivery"])
        ),
        "transport_unit": pd.DataFrame(
            list(tus.values()), columns=list(DOCUMENT_TABLES["transport_unit"])
        ),
        "wave": pd.DataFrame(list(waves.values()), columns=list(DOCUMENT_TABLES["wave"])),
        "outbound_delivery_order": pd.DataFrame(
            list(odos.values()), columns=list(DOCUMENT_TABLES["outbound_delivery_order"])
        ),
        "odo_item": pd.DataFrame(odo_item_rows, columns=list(DOCUMENT_TABLES["odo_item"])),
        "warehouse_order": pd.DataFrame(
            list(wos.values()), columns=list(DOCUMENT_TABLES["warehouse_order"])
        ),
        "warehouse_task": pd.DataFrame(
            tasks, columns=list(DOCUMENT_TABLES["warehouse_task"])
        ),
    }
    return docs, histories
