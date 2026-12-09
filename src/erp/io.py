"""CSV import / export with mapping, validation, and explicit reject reporting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.erp.adapter import to_engine_frames
from src.erp.schema import MASTER_TABLES

__all__ = ["export_erp_tables", "import_folder"]

_REQUIRED_IMPORT_TABLES = (
    "storage_bin",
    "product",
    "fixed_bin_assignment",
    "transport_unit",
    "outbound_delivery_order",
    "odo_item",
    "inbound_delivery",
)


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    for i, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return line[:i]
    return line


def _parse_scalar(text: str) -> Any:
    val = text.strip()
    if (val.startswith('"') and val.endswith('"')) or (
        val.startswith("'") and val.endswith("'")
    ):
        return val[1:-1]
    low = val.lower()
    if low in ("null", "~", ""):
        return None
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Minimal pure-Python nested mapping parser for mapping.yaml files."""
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]

    for raw_line in text.splitlines():
        cleaned = _strip_yaml_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        stripped = cleaned.lstrip(" ")
        if ":" not in stripped:
            continue
        key, _, rest = stripped.partition(":")
        key = key.strip().strip("\"'")
        rest = rest.strip()

        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if rest == "":
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_scalar(rest)
    return root


def _load_mapping(mapping_path: Path | None) -> dict[str, Any]:
    if mapping_path is None:
        return {}
    text = Path(mapping_path).read_text(encoding="utf-8")
    if Path(mapping_path).suffix.lower() == ".json":
        return json.loads(text)
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(text)
        return loaded if isinstance(loaded, dict) else {}
    except ImportError:
        return _parse_simple_yaml(text)


def export_erp_tables(tables: dict[str, pd.DataFrame], out_dir: Path | str) -> list[Path]:
    """Write every ERP table as ``<table>.csv`` in ``out_dir``."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, df in tables.items():
        path = dest / f"{name}.csv"
        df.to_csv(path, index=False, lineterminator="\n")
        written.append(path)
    return written


def _apply_table_mapping(
    df: pd.DataFrame, table_name: str, mapping: dict[str, Any]
) -> pd.DataFrame:
    out = df.copy()
    col_map = mapping.get("columns", {}).get(table_name, {})
    if col_map:
        out = out.rename(columns=col_map)
    defaults = mapping.get("defaults", {}).get(table_name, {})
    for col, val in defaults.items():
        if col not in out.columns:
            out[col] = val
    return out


def _validate_and_filter(
    tables: dict[str, pd.DataFrame],
) -> tuple[dict[str, pd.DataFrame], list[dict[str, Any]]]:
    rejects: list[dict[str, Any]] = []
    clean: dict[str, pd.DataFrame] = {}

    def _reject(table: str, idx: Any, reason: str, row: pd.Series) -> None:
        rejects.append(
            {
                "table": table,
                "row_index": int(idx) if isinstance(idx, (int,)) else str(idx),
                "reason": reason,
                "raw_row": json.dumps(row.where(row.notna(), None).to_dict(), default=str),
            }
        )

    # 1) storage_bin
    sb = tables["storage_bin"].copy()
    keep_sb = []
    seen_bins: set[str] = set()
    for idx, row in sb.iterrows():
        bid = row.get("bin_id")
        if pd.isna(bid) or str(bid).strip() == "":
            _reject("storage_bin", idx, "missing bin_id", row)
            continue
        bid_s = str(bid)
        if bid_s in seen_bins:
            _reject("storage_bin", idx, "duplicate bin_id", row)
            continue
        if pd.isna(row.get("x")) or pd.isna(row.get("y")):
            _reject("storage_bin", idx, "missing coordinates x/y", row)
            continue
        seen_bins.add(bid_s)
        keep_sb.append(idx)
    clean["storage_bin"] = sb.loc[keep_sb].reset_index(drop=True)
    valid_rack_bins = set(
        clean["storage_bin"].loc[clean["storage_bin"]["storage_type"] == "RACK", "bin_id"].astype(str)
    )

    # 2) product
    prod = tables["product"].copy()
    keep_prod = []
    seen_skus: set[str] = set()
    for idx, row in prod.iterrows():
        pid = row.get("product_id")
        if pd.isna(pid) or str(pid).strip() == "":
            _reject("product", idx, "missing product_id", row)
            continue
        pid_s = str(pid)
        if pid_s in seen_skus:
            _reject("product", idx, "duplicate product_id", row)
            continue
        if float(row.get("volume_l", 0)) <= 0 or float(row.get("weight_kg", 0)) <= 0:
            _reject("product", idx, "volume_l and weight_kg must be > 0", row)
            continue
        seen_skus.add(pid_s)
        keep_prod.append(idx)
    clean["product"] = prod.loc[keep_prod].reset_index(drop=True)
    valid_skus = set(clean["product"]["product_id"].astype(str))

    # 3) fixed_bin_assignment
    fba = tables["fixed_bin_assignment"].copy()
    keep_fba = []
    for idx, row in fba.iterrows():
        pid = str(row.get("product_id", ""))
        bid = str(row.get("bin_id", ""))
        if pid not in valid_skus:
            _reject("fixed_bin_assignment", idx, f"unknown product_id '{pid}'", row)
            continue
        if bid not in valid_rack_bins:
            _reject("fixed_bin_assignment", idx, f"unknown or non-RACK bin_id '{bid}'", row)
            continue
        keep_fba.append(idx)
    clean["fixed_bin_assignment"] = fba.loc[keep_fba].reset_index(drop=True)

    # 4) transport_unit
    tu = tables["transport_unit"].copy()
    keep_tu = []
    seen_tu: set[str] = set()
    for idx, row in tu.iterrows():
        tid = row.get("tu_id")
        if pd.isna(tid) or str(tid).strip() == "":
            _reject("transport_unit", idx, "missing tu_id", row)
            continue
        tid_s = str(tid)
        if tid_s in seen_tu:
            _reject("transport_unit", idx, "duplicate tu_id", row)
            continue
        if int(row.get("capacity_orders", 0)) <= 0:
            _reject("transport_unit", idx, "capacity_orders must be > 0", row)
            continue
        seen_tu.add(tid_s)
        keep_tu.append(idx)
    clean["transport_unit"] = tu.loc[keep_tu].reset_index(drop=True)
    valid_tus = set(clean["transport_unit"]["tu_id"].astype(str))

    # 5) outbound_delivery_order
    odo = tables["outbound_delivery_order"].copy()
    keep_odo = []
    seen_odo: set[str] = set()
    for idx, row in odo.iterrows():
        oid = row.get("odo_id")
        if pd.isna(oid) or str(oid).strip() == "":
            _reject("outbound_delivery_order", idx, "missing odo_id", row)
            continue
        oid_s = str(oid)
        if oid_s in seen_odo:
            _reject("outbound_delivery_order", idx, "duplicate odo_id", row)
            continue
        ptu = str(row.get("promised_tu_id", ""))
        if ptu not in valid_tus:
            _reject("outbound_delivery_order", idx, f"unknown promised_tu_id '{ptu}'", row)
            continue
        seen_odo.add(oid_s)
        keep_odo.append(idx)
    clean["outbound_delivery_order"] = odo.loc[keep_odo].reset_index(drop=True)
    valid_odos = set(clean["outbound_delivery_order"]["odo_id"].astype(str))

    # 6) odo_item
    items = tables["odo_item"].copy()
    keep_items = []
    for idx, row in items.iterrows():
        oid = str(row.get("odo_id", ""))
        pid = str(row.get("product_id", ""))
        qty = row.get("qty", 0)
        if oid not in valid_odos:
            _reject("odo_item", idx, f"unknown odo_id '{oid}'", row)
            continue
        if pid not in valid_skus:
            _reject("odo_item", idx, f"unknown product_id '{pid}'", row)
            continue
        if pd.isna(qty) or int(qty) <= 0:
            _reject("odo_item", idx, f"qty must be > 0, got {qty}", row)
            continue
        keep_items.append(idx)
    clean["odo_item"] = items.loc[keep_items].reset_index(drop=True)

    # 7) inbound_delivery
    inb = tables["inbound_delivery"].copy()
    keep_inb = []
    for idx, row in inb.iterrows():
        iid = row.get("inbound_id")
        pid = str(row.get("product_id", ""))
        qty = row.get("qty", 0)
        if pd.isna(iid) or str(iid).strip() == "":
            _reject("inbound_delivery", idx, "missing inbound_id", row)
            continue
        if pid not in valid_skus:
            _reject("inbound_delivery", idx, f"unknown product_id '{pid}'", row)
            continue
        if pd.isna(qty) or int(qty) <= 0:
            _reject("inbound_delivery", idx, f"qty must be > 0, got {qty}", row)
            continue
        keep_inb.append(idx)
    clean["inbound_delivery"] = inb.loc[keep_inb].reset_index(drop=True)

    for optional in ("storage_type", "resource", "wave"):
        if optional in tables:
            clean[optional] = tables[optional].copy()

    return clean, rejects


def import_folder(
    folder: Path | str,
    *,
    mapping_path: Path | str | None = None,
    out_dir: Path | str | None = None,
    scenario: str | None = None,
) -> dict[str, Any]:
    """Import ERP CSVs from ``folder``, validate rows, write ``rejects.csv``, and build engine frames."""
    src_dir = Path(folder)
    mapping = _load_mapping(Path(mapping_path) if mapping_path is not None else None)
    table_aliases = mapping.get("tables", {})

    raw_tables: dict[str, pd.DataFrame] = {}
    for canonical in (*_REQUIRED_IMPORT_TABLES, "storage_type", "resource", "wave"):
        filename = table_aliases.get(canonical, f"{canonical}.csv")
        csv_path = src_dir / filename
        if not csv_path.exists():
            if canonical in _REQUIRED_IMPORT_TABLES:
                raise FileNotFoundError(f"Required ERP table '{filename}' not found in {src_dir}")
            continue
        raw_tables[canonical] = _apply_table_mapping(
            pd.read_csv(csv_path), canonical, mapping
        )

    clean_tables, rejects = _validate_and_filter(raw_tables)
    engine_frames = to_engine_frames(clean_tables, scenario=scenario)

    rejects_df = pd.DataFrame(
        rejects, columns=["table", "row_index", "reason", "raw_row"]
    )
    report = {
        "rows_in": {k: int(len(v)) for k, v in raw_tables.items()},
        "rows_accepted": {k: int(len(v)) for k, v in clean_tables.items()},
        "n_rejected": int(len(rejects_df)),
        "rejected_by_table": (
            rejects_df["table"].value_counts().to_dict() if not rejects_df.empty else {}
        ),
    }

    if out_dir is not None:
        dest = Path(out_dir)
        dest.mkdir(parents=True, exist_ok=True)
        rejects_df.to_csv(dest / "rejects.csv", index=False, lineterminator="\n")
        (dest / "validation_report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )

    return {
        "erp_tables": clean_tables,
        "engine_frames": engine_frames,
        "rejects": rejects_df,
        "report": report,
    }


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ERP / WMS CSV import and export tool.")
    sub = parser.add_subparsers(dest="command", required=True)

    imp = sub.add_parser("import", help="Import ERP CSVs from a folder")
    imp.add_argument("folder", type=Path, help="Input directory containing ERP CSV tables")
    imp.add_argument("--mapping", type=Path, default=None, help="Optional mapping.yaml/.json")
    imp.add_argument("--out", type=Path, default=None, help="Directory for rejects.csv and report")
    imp.add_argument("--scenario", type=str, default=None, help="Optional scenario filter")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_cli().parse_args(argv)
    if args.command == "import":
        res = import_folder(
            args.folder,
            mapping_path=args.mapping,
            out_dir=args.out,
            scenario=args.scenario,
        )
        print(json.dumps(res["report"], indent=2))


if __name__ == "__main__":
    main()
