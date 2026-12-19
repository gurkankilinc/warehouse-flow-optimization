"""Generate bilingual, print-ready executive reports (HTML, Markdown, JSON).

Reads completed experiment CSV artifacts from ``reports/`` without requiring
Streamlit or any external CDN/network assets. Produces pure inline CSS and
inline SVG charts suitable for direct browser viewing, PDF printing, and
automated distribution.
"""

from __future__ import annotations

import argparse
import html
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.whatif import compute_roi
from config import REPORTS_DIR

__all__ = [
    "build_executive_report_data",
    "render_executive_markdown",
    "render_executive_html",
    "export_executive_report",
    "main",
]

REPORT_VERSION = "1.0.0"
SLA_THRESHOLD = 0.95
SUPPORTED_LANGS = ("en", "tr")
SUPPORTED_FORMATS = ("html", "md", "json")

_LABELS: dict[str, dict[str, str]] = {
    "en": {
        "title": "Warehouse Flow Optimization — Executive Report",
        "subtitle": "End-to-End Service Level, Capacity, Resilience & Financial Impact Summary",
        "version": "Version",
        "generated": "Generated",
        "no_data": "No data available for this section.",
        "sec_headline": "1. Headline KPIs",
        "sec_roi": "2. Annualized Financial Impact (ROI)",
        "sec_ablation": "3. Policy Ablation & Scenario Summary",
        "sec_load_curve": "4. Load Curve & Capacity Cliff",
        "sec_stress": "5. Stress Testing & Robustness",
        "sec_phase3": "6. Phase 3 — Loading, Slotting & ML Studies",
        "sec_phase5": "7. Phase 5 — Routing, Reslotting & Operations",
        "sec_phase6": "8. Phase 6 — Bottleneck Remediation & B2C vs B2B",
        "kpi_opt_ot": "Optimized On-Time Rate",
        "kpi_base_ot": "Baseline On-Time Rate",
        "kpi_missed_red": "Missed Orders Reduction",
        "kpi_walk_dist": "Walk Distance / Line",
        "kpi_cap_ceiling": "SLA Capacity Ceiling (≥95%)",
        "kpi_orders_day": "Reference Volume",
        "roi_net_value": "Net Annual Value",
        "roi_sla_savings": "Annual SLA Savings",
        "roi_misses_avoided": "Late Orders Avoided / Yr",
        "roi_cap_labor": "Avoided Capacity Labor Value",
        "roi_equiv_pickers": "Equivalent Pickers Saved",
        "roi_annual_orders": "Annual Orders",
        "chart_ablation_title": "Scenario On-Time Rates vs 95% SLA Target",
        "chart_load_title": "Capacity Cliff: On-Time Rate vs Daily Order Volume",
        "legend_baseline": "Baseline",
        "legend_optimized": "Optimized",
        "legend_sla": "95% SLA Target",
        "axis_orders_day": "Orders / Day",
        "axis_on_time": "On-Time Rate (%)",
        "sub_loading": "Loading & Staging Study",
        "sub_slotting": "Slotting Study",
        "sub_ml3": "ML Dispatch / Risk E2E Study",
        "sub_routing": "Routing Benchmark (Cross-Aisles)",
        "sub_reslotting": "Dynamic Reslotting Study",
        "sub_operations": "Operations Realism Study",
        "sub_bottleneck": "Bottleneck Remediation",
        "sub_b2c_b2b": "B2C vs B2B Flow Study",
        "sub_deltas": "Paired Deltas vs Baseline",
        "vs_baseline": "vs baseline",
        "footer": "Generated offline by Warehouse Flow Optimization v1.0.0 — zero external dependencies.",
        "table_empty": "No artifact data found in reports directory.",
        "col_scenario": "Scenario",
        "col_metric": "Metric",
        "col_value": "Value",
        "col_condition": "Condition",
        "col_baseline": "Baseline",
        "col_optimized": "Optimized",
        "col_delta": "Delta",
        "col_ci95": "95% CI",
        "col_holds_up": "Holds Up",
        "sub_missed": "missed",
        "sub_per_day": "/ day",
    },
    "tr": {
        "title": "Depo Akış Optimizasyonu — Yönetici Raporu",
        "subtitle": "Uçtan Uca Hizmet Seviyesi, Kapasite, Dayanıklılık ve Finansal Etki Özeti",
        "version": "Sürüm",
        "generated": "Oluşturulma",
        "no_data": "Bu bölüm için veri bulunmuyor.",
        "sec_headline": "1. Öne Çıkan KPI'lar",
        "sec_roi": "2. Yıllıklandırılmış Finansal Etki (ROI)",
        "sec_ablation": "3. Politika Ablasyonu ve Senaryo Özeti",
        "sec_load_curve": "4. Yük Eğrisi ve Kapasite Eşiği",
        "sec_stress": "5. Stres Testleri ve Dayanıklılık",
        "sec_phase3": "6. Faz 3 — Yükleme, Slotlama ve ML Çalışmaları",
        "sec_phase5": "7. Faz 5 — Rotalama, Yeniden Slotlama ve Operasyon",
        "sec_phase6": "8. Faz 6 — Darboğaz İyileştirme ve B2C / B2B",
        "kpi_opt_ot": "Optimize Zamanında Teslim",
        "kpi_base_ot": "Baz Zamanında Teslim",
        "kpi_missed_red": "Geciken Sipariş Azalması",
        "kpi_walk_dist": "Satır Başı Yürüme Mesafesi",
        "kpi_cap_ceiling": "SLA Kapasite Tavanı (≥%95)",
        "kpi_orders_day": "Referans Hacim",
        "roi_net_value": "Net Yıllık Değer",
        "roi_sla_savings": "Yıllık SLA Tasarrufu",
        "roi_misses_avoided": "Önlenen Geç Sipariş / Yıl",
        "roi_cap_labor": "Kapasite Kaynaklı İşgücü Değeri",
        "roi_equiv_pickers": "Eşdeğer Toplayıcı Tasarrufu",
        "roi_annual_orders": "Yıllık Sipariş",
        "chart_ablation_title": "Senaryo Zamanında Teslim Oranları ve %95 SLA Hedefi",
        "chart_load_title": "Kapasite Eşiği: Günlük Sipariş Hacmine Göre Zamanında Teslim",
        "legend_baseline": "Baz (Baseline)",
        "legend_optimized": "Optimize",
        "legend_sla": "%95 SLA Hedefi",
        "axis_orders_day": "Sipariş / Gün",
        "axis_on_time": "Zamanında Teslim (%)",
        "sub_loading": "Yükleme ve Hazırlama (Staging) Çalışması",
        "sub_slotting": "Slotlama Çalışması",
        "sub_ml3": "ML Dağıtım / Risk Uçtan Uca Çalışması",
        "sub_routing": "Rotalama Kıyaslaması (Çapraz Koridor)",
        "sub_reslotting": "Dinamik Yeniden Slotlama Çalışması",
        "sub_operations": "Operasyonel Gerçekçilik Çalışması",
        "sub_bottleneck": "Darboğaz İyileştirme",
        "sub_b2c_b2b": "B2C ve B2B Akış Çalışması",
        "sub_deltas": "Baza Göre Eşleştirilmiş Farklar",
        "vs_baseline": "baza göre",
        "footer": "Depo Akış Optimizasyonu v1.0.0 tarafından çevrimdışı üretilmiştir — harici bağımlılık yoktur.",
        "table_empty": "Rapor dizininde veri dosyası bulunamadı.",
        "col_scenario": "Senaryo",
        "col_metric": "Metrik",
        "col_value": "Değer",
        "col_condition": "Koşul",
        "col_baseline": "Baz",
        "col_optimized": "Optimize",
        "col_delta": "Fark",
        "col_ci95": "%95 GA",
        "col_holds_up": "Dayanıklı",
        "sub_missed": "gecikme",
        "sub_per_day": "/ gün",
    },
}


def _validate_lang(lang: str) -> str:
    if lang not in SUPPORTED_LANGS:
        raise ValueError(f"Unsupported language {lang!r}; expected one of {SUPPORTED_LANGS}.")
    return lang


def _clean_value(value: Any) -> Any:
    """Convert numpy/pandas scalars and non-finite floats into JSON-safe Python values."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if math.isnan(fval) or math.isinf(fval):
            return None
        return fval
    if isinstance(value, dict):
        return {str(k): _clean_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_value(v) for v in value]
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, Path):
        return str(value)
    return str(value) if not isinstance(value, str) else value


def _to_float(value: Any) -> float | None:
    cleaned = _clean_value(value)
    if cleaned is None or isinstance(cleaned, bool):
        return None
    try:
        fval = float(cleaned)
    except (TypeError, ValueError):
        return None
    if math.isnan(fval) or math.isinf(fval):
        return None
    return fval


def _read_csv_safe(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    try:
        df = pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError):
        return None
    if df.empty:
        return None
    return df


def _read_multiindex_csv_safe(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    try:
        df = pd.read_csv(path, header=[0, 1], index_col=0)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError, ValueError):
        return None
    if df.empty:
        return None
    return df


def _df_to_records(df: pd.DataFrame | None) -> list[dict[str, Any]]:
    if df is None or df.empty:
        return []
    records: list[dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        records.append({str(k): _clean_value(v) for k, v in row.items()})
    return records


def _parse_scenario_summary(path: Path) -> list[dict[str, Any]]:
    df = _read_multiindex_csv_safe(path)
    if df is None:
        return []
    records: list[dict[str, Any]] = []
    for scenario_name, row in df.iterrows():
        rec: dict[str, Any] = {"scenario": str(scenario_name)}
        for col in df.columns:
            if isinstance(col, tuple) and len(col) == 2:
                key = f"{col[0]}_{col[1]}" if col[1] else str(col[0])
            else:
                key = str(col)
            rec[key] = _clean_value(row[col])
        records.append(rec)
    return records


def _parse_load_curve(path: Path) -> list[dict[str, Any]]:
    df = _read_multiindex_csv_safe(path)
    if df is None:
        return []
    records: list[dict[str, Any]] = []
    for orders_val, row in df.iterrows():
        rec: dict[str, Any] = {"orders_per_day": _clean_value(orders_val)}
        for col in df.columns:
            if isinstance(col, tuple) and len(col) == 2:
                metric, scenario = str(col[0]), str(col[1])
                rec[f"{scenario}_{metric}"] = _clean_value(row[col])
            else:
                rec[str(col)] = _clean_value(row[col])
        records.append(rec)
    records.sort(key=lambda r: (_to_float(r.get("orders_per_day")) or 0.0))
    return records


def _capacity_ceiling(
    load_curve: list[dict[str, Any]], key: str, threshold: float = SLA_THRESHOLD
) -> float | None:
    qualifying = [
        _to_float(row.get("orders_per_day"))
        for row in load_curve
        if (_to_float(row.get(key)) is not None and (_to_float(row.get(key)) or 0.0) >= threshold)
    ]
    valid = [v for v in qualifying if v is not None]
    return max(valid) if valid else None


def build_executive_report_data(
    reports_dir: Path | str = REPORTS_DIR,
    *,
    orders_per_day: float = 200.0,
    late_penalty_per_order: float = 25.0,
    picker_hourly_cost: float = 22.0,
) -> dict[str, Any]:
    """Load available experiment CSVs and compile a JSON-serializable executive summary dict."""
    rdir = Path(reports_dir)

    scenario_summary = _parse_scenario_summary(rdir / "scenario_summary.csv")
    scenario_deltas = _df_to_records(_read_csv_safe(rdir / "scenario_deltas.csv"))
    load_curve = _parse_load_curve(rdir / "load_curve.csv")
    stress_summary = _df_to_records(_read_csv_safe(rdir / "stress_summary.csv"))

    by_scenario = {str(r.get("scenario", "")): r for r in scenario_summary}
    base_row = by_scenario.get("baseline", {})
    opt_row = by_scenario.get("optimized", {})

    base_ot = _to_float(base_row.get("on_time_rate_mean"))
    opt_ot = _to_float(opt_row.get("on_time_rate_mean"))
    base_dist = _to_float(base_row.get("distance_per_line_m_mean"))
    opt_dist = _to_float(opt_row.get("distance_per_line_m_mean"))

    base_missed_pct = (1.0 - base_ot) * 100.0 if base_ot is not None else None
    opt_missed_pct = (1.0 - opt_ot) * 100.0 if opt_ot is not None else None
    if base_missed_pct is not None and opt_missed_pct is not None and base_missed_pct > 0:
        missed_reduction_pct = ((base_missed_pct - opt_missed_pct) / base_missed_pct) * 100.0
    else:
        missed_reduction_pct = None

    delta_ot_pp = (
        (opt_ot - base_ot) * 100.0 if (base_ot is not None and opt_ot is not None) else None
    )
    distance_delta_m = (
        (opt_dist - base_dist) if (base_dist is not None and opt_dist is not None) else None
    )
    if base_dist is not None and opt_dist is not None and base_dist > 0:
        distance_relative_pct = ((opt_dist - base_dist) / base_dist) * 100.0
    else:
        distance_relative_pct = None

    base_ceiling = _capacity_ceiling(load_curve, "baseline_on_time_rate")
    opt_ceiling = _capacity_ceiling(load_curve, "optimized_on_time_rate")
    if base_ceiling is not None and opt_ceiling is not None and base_ceiling > 0:
        capacity_gain_pct = ((opt_ceiling - base_ceiling) / base_ceiling) * 100.0
    else:
        capacity_gain_pct = None

    roi_raw = compute_roi(
        orders_per_day=float(orders_per_day),
        baseline_on_time=0.0 if base_ot is None else base_ot,
        optimized_on_time=0.0 if opt_ot is None else opt_ot,
        late_penalty_per_order=float(late_penalty_per_order),
        picker_hourly_cost=float(picker_hourly_cost),
        capacity_gain_pct=0.0 if capacity_gain_pct is None else capacity_gain_pct,
    )

    headline = {
        "baseline_on_time_rate": base_ot,
        "optimized_on_time_rate": opt_ot,
        "delta_on_time_pp": delta_ot_pp,
        "baseline_missed_pct": base_missed_pct,
        "optimized_missed_pct": opt_missed_pct,
        "missed_reduction_pct": missed_reduction_pct,
        "baseline_distance_per_line_m": base_dist,
        "optimized_distance_per_line_m": opt_dist,
        "distance_delta_m": distance_delta_m,
        "distance_relative_pct": distance_relative_pct,
        "baseline_capacity_ceiling_orders_per_day": base_ceiling,
        "optimized_capacity_ceiling_orders_per_day": opt_ceiling,
        "capacity_gain_pct": capacity_gain_pct,
        "orders_per_day": float(orders_per_day),
        "late_penalty_per_order": float(late_penalty_per_order),
        "picker_hourly_cost": float(picker_hourly_cost),
        "has_scenario_data": bool(scenario_summary),
        "has_load_curve": bool(load_curve),
    }

    payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "version": REPORT_VERSION,
        "headline": _clean_value(headline),
        "roi": _clean_value(roi_raw),
        "ablation": {
            "summary": scenario_summary,
            "deltas": scenario_deltas,
        },
        "stress": stress_summary,
        "load_curve": load_curve,
        "phase3": {
            "loading_study": _df_to_records(_read_csv_safe(rdir / "loading_study.csv")),
            "slotting_study": _df_to_records(_read_csv_safe(rdir / "slotting_study.csv")),
            "ml3_study_e2e": _df_to_records(_read_csv_safe(rdir / "ml3_study_e2e.csv")),
        },
        "phase5": {
            "routing_benchmark": _df_to_records(_read_csv_safe(rdir / "routing_benchmark.csv")),
            "reslotting_study": _df_to_records(_read_csv_safe(rdir / "reslotting_study.csv")),
            "operations_study": _df_to_records(_read_csv_safe(rdir / "operations_study.csv")),
        },
        "phase6": {
            "bottleneck_remediation": _df_to_records(
                _read_csv_safe(rdir / "bottleneck_remediation.csv")
            ),
            "b2c_vs_b2b_study": _df_to_records(_read_csv_safe(rdir / "b2c_vs_b2b_study.csv")),
        },
    }
    return payload


def _fmt_pct(value: Any, decimals: int = 2) -> str:
    fval = _to_float(value)
    return "—" if fval is None else f"{fval * 100.0:.{decimals}f}%"


def _fmt_num(value: Any, decimals: int = 2, suffix: str = "") -> str:
    fval = _to_float(value)
    return "—" if fval is None else f"{fval:,.{decimals}f}{suffix}"


def _fmt_signed_pp(value: Any, decimals: int = 2) -> str:
    fval = _to_float(value)
    return "—" if fval is None else f"{fval:+.{decimals}f} pp"


def _fmt_currency(value: Any, decimals: int = 0) -> str:
    fval = _to_float(value)
    if fval is None:
        return "—"
    sign = "-" if fval < 0 else ""
    return f"{sign}${abs(fval):,.{decimals}f}"


def _fmt_cell(value: Any, col: str = "") -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (int, float)):
        if math.isnan(float(value)) or math.isinf(float(value)):
            return "—"
        col_l = col.lower()
        if any(k in col_l for k in ("rate", "baseline", "optimized")) and 0.0 <= float(value) <= 1.0:
            if col_l not in ("n_tours", "n_load_teams", "n_cross_aisles"):
                return f"{float(value) * 100.0:.2f}%"
        if isinstance(value, int):
            return f"{value:,}"
        return f"{float(value):,.3f}" if abs(float(value)) < 10 else f"{float(value):,.2f}"
    return str(value)


def _md_table(rows: list[dict[str, Any]], columns: list[str] | None = None) -> str:
    if not rows:
        return ""
    cols = columns or list(rows[0].keys())
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = [
        "| " + " | ".join(_fmt_cell(row.get(c), c).replace("|", "\\|") for c in cols) + " |"
        for row in rows
    ]
    return "\n".join([header, sep, *body])


def render_executive_markdown(data: dict[str, Any], *, lang: str = "en") -> str:
    """Render a concise bilingual Markdown executive summary from report data."""
    lang = _validate_lang(lang)
    t = _LABELS[lang]
    hl = data.get("headline") or {}
    roi = data.get("roi") or {}
    lines: list[str] = [
        f"# {t['title']}",
        "",
        f"*{t['subtitle']}*",
        "",
        f"- **{t['version']}:** `{data.get('version', REPORT_VERSION)}`",
        f"- **{t['generated']}:** `{data.get('generated_at', '—')}`",
        "",
        f"## {t['sec_headline']}",
        "",
        f"| {t['col_metric']} | {t['col_value']} |",
        "| --- | --- |",
        f"| {t['kpi_opt_ot']} | {_fmt_pct(hl.get('optimized_on_time_rate'))} ({_fmt_signed_pp(hl.get('delta_on_time_pp'))} {t['vs_baseline']}) |",
        f"| {t['kpi_base_ot']} | {_fmt_pct(hl.get('baseline_on_time_rate'))} |",
        f"| {t['kpi_missed_red']} | {_fmt_num(hl.get('missed_reduction_pct'), 1, '%')} ({_fmt_num(hl.get('baseline_missed_pct'), 2, '%')} → {_fmt_num(hl.get('optimized_missed_pct'), 2, '%')}) |",
        f"| {t['kpi_walk_dist']} | {_fmt_num(hl.get('optimized_distance_per_line_m'), 2, ' m')} ({_fmt_num(hl.get('distance_relative_pct'), 1, '%')} {t['vs_baseline']}) |",
        f"| {t['kpi_cap_ceiling']} | {_fmt_num(hl.get('baseline_capacity_ceiling_orders_per_day'), 0)} → {_fmt_num(hl.get('optimized_capacity_ceiling_orders_per_day'), 0)} ({_fmt_num(hl.get('capacity_gain_pct'), 1, '%')}) |",
        f"| {t['kpi_orders_day']} | {_fmt_num(hl.get('orders_per_day'), 0)} |",
        "",
        f"## {t['sec_roi']}",
        "",
        f"| {t['col_metric']} | {t['col_value']} |",
        "| --- | --- |",
        f"| {t['roi_net_value']} | {_fmt_currency(roi.get('net_annual_value'))} |",
        f"| {t['roi_sla_savings']} | {_fmt_currency(roi.get('annual_sla_savings'))} |",
        f"| {t['roi_misses_avoided']} | {_fmt_num(roi.get('annual_misses_avoided'), 0)} |",
        f"| {t['roi_cap_labor']} | {_fmt_currency(roi.get('capacity_avoided_labor_value'))} |",
        f"| {t['roi_equiv_pickers']} | {_fmt_num(roi.get('equivalent_pickers_saved'), 2)} |",
        f"| {t['roi_annual_orders']} | {_fmt_num(roi.get('annual_orders'), 0)} |",
        "",
        f"## {t['sec_ablation']}",
        "",
    ]

    ablation = data.get("ablation") or {}
    ab_summary = ablation.get("summary") or []
    if ab_summary:
        cols = [
            c
            for c in [
                "scenario",
                "on_time_rate_mean",
                "on_time_rate_std",
                "distance_per_line_m_mean",
                "total_distance_km_mean",
                "picker_utilisation_mean",
                "orders_rolled_mean",
            ]
            if c in ab_summary[0]
        ]
        lines.append(_md_table(ab_summary, cols))
    else:
        lines.append(f"_{t['no_data']}_")

    ab_deltas = ablation.get("deltas") or []
    if ab_deltas:
        lines.extend(["", f"### {t['sub_deltas']}", "", _md_table(ab_deltas)])

    lines.extend(["", f"## {t['sec_load_curve']}", ""])
    load_curve = data.get("load_curve") or []
    if load_curve:
        lines.append(_md_table(load_curve))
    else:
        lines.append(f"_{t['no_data']}_")

    lines.extend(["", f"## {t['sec_stress']}", ""])
    stress = data.get("stress") or []
    if stress:
        lines.append(_md_table(stress))
    else:
        lines.append(f"_{t['no_data']}_")

    for sec_key, section_name, sub_map in [
        (
            "phase3",
            t["sec_phase3"],
            [
                ("loading_study", t["sub_loading"]),
                ("slotting_study", t["sub_slotting"]),
                ("ml3_study_e2e", t["sub_ml3"]),
            ],
        ),
        (
            "phase5",
            t["sec_phase5"],
            [
                ("routing_benchmark", t["sub_routing"]),
                ("reslotting_study", t["sub_reslotting"]),
                ("operations_study", t["sub_operations"]),
            ],
        ),
        (
            "phase6",
            t["sec_phase6"],
            [
                ("bottleneck_remediation", t["sub_bottleneck"]),
                ("b2c_vs_b2b_study", t["sub_b2c_b2b"]),
            ],
        ),
    ]:
        sec_dict = data.get(sec_key) or {}
        populated = [(k, lbl, sec_dict.get(k) or []) for k, lbl in sub_map if sec_dict.get(k)]
        if populated:
            lines.extend(["", f"## {section_name}"])
            for _, lbl, rows in populated:
                lines.extend(["", f"### {lbl}", "", _md_table(rows)])
        elif sec_key != "phase6":
            lines.extend(["", f"## {section_name}", "", f"_{t['no_data']}_"])

    lines.extend(["", "---", f"*{t['footer']}*", ""])
    return "\n".join(lines)


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _render_ablation_svg(summary: list[dict[str, Any]], t: dict[str, str]) -> str:
    """Render an inline SVG horizontal bar chart of scenario on-time rates."""
    items = [
        (str(r.get("scenario", "")), _to_float(r.get("on_time_rate_mean")))
        for r in summary
        if _to_float(r.get("on_time_rate_mean")) is not None
    ]
    width = 760
    if not items:
        return (
            f'<svg viewBox="0 0 {width} 120" width="100%" role="img" '
            f'aria-label="{_esc(t["chart_ablation_title"])}" xmlns="http://www.w3.org/2000/svg">'
            f'<rect x="0" y="0" width="{width}" height="120" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>'
            f'<text x="{width // 2}" y="66" text-anchor="middle" fill="#64748b" font-size="14">'
            f'{_esc(t["no_data"])}</text></svg>'
        )

    bar_h = 26
    gap = 12
    pad_top = 42
    pad_bottom = 36
    pad_left = 155
    pad_right = 72
    plot_w = width - pad_left - pad_right
    plot_h = len(items) * (bar_h + gap) - gap
    height = pad_top + plot_h + pad_bottom

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
        f'aria-label="{_esc(t["chart_ablation_title"])}" xmlns="http://www.w3.org/2000/svg">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="#ffffff" stroke="#e2e8f0"/>',
        f'<text x="16" y="24" fill="#0f172a" font-size="14" font-weight="600">'
        f'{_esc(t["chart_ablation_title"])}</text>',
    ]

    # Grid lines 0, 25, 50, 75, 100
    for tick in (0, 25, 50, 75, 100):
        x = pad_left + (tick / 100.0) * plot_w
        parts.append(
            f'<line x1="{x:.1f}" y1="{pad_top - 4}" x2="{x:.1f}" y2="{pad_top + plot_h + 4}" '
            f'stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{pad_top + plot_h + 20}" text-anchor="middle" '
            f'fill="#64748b" font-size="11">{tick}%</text>'
        )

    for idx, (name, val) in enumerate(items):
        clamped = max(0.0, min(1.0, float(val or 0.0)))
        y = pad_top + idx * (bar_h + gap)
        bw = clamped * plot_w
        name_l = name.lower()
        if name_l == "optimized":
            fill = "#0f766e"
        elif name_l == "baseline":
            fill = "#64748b"
        elif clamped >= SLA_THRESHOLD:
            fill = "#0284c7"
        else:
            fill = "#94a3b8"
        parts.append(
            f'<text x="{pad_left - 10}" y="{y + bar_h * 0.66:.1f}" text-anchor="end" '
            f'fill="#1e293b" font-size="12" font-weight="500">{_esc(name)}</text>'
        )
        parts.append(
            f'<rect x="{pad_left}" y="{y}" width="{bw:.1f}" height="{bar_h}" rx="4" fill="{fill}"/>'
        )
        parts.append(
            f'<text x="{pad_left + bw + 8:.1f}" y="{y + bar_h * 0.66:.1f}" '
            f'fill="#0f172a" font-size="12" font-weight="600">{clamped * 100.0:.2f}%</text>'
        )

    # 95% SLA vertical line
    sla_x = pad_left + SLA_THRESHOLD * plot_w
    parts.append(
        f'<line x1="{sla_x:.1f}" y1="{pad_top - 6}" x2="{sla_x:.1f}" y2="{pad_top + plot_h + 6}" '
        f'stroke="#dc2626" stroke-width="1.5" stroke-dasharray="5,4"/>'
    )
    parts.append(
        f'<text x="{sla_x:.1f}" y="{pad_top - 10}" text-anchor="middle" '
        f'fill="#dc2626" font-size="10" font-weight="600">95% SLA</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _render_load_curve_svg(load_curve: list[dict[str, Any]], t: dict[str, str]) -> str:
    """Render an inline SVG dual-series line chart for the load curve capacity cliff."""
    width = 760
    height = 290
    parsed = []
    for r in load_curve:
        x = _to_float(r.get("orders_per_day"))
        yb = _to_float(r.get("baseline_on_time_rate"))
        yo = _to_float(r.get("optimized_on_time_rate"))
        if x is not None and (yb is not None or yo is not None):
            parsed.append((x, yb, yo))

    if not parsed:
        return (
            f'<svg viewBox="0 0 {width} 120" width="100%" role="img" '
            f'aria-label="{_esc(t["chart_load_title"])}" xmlns="http://www.w3.org/2000/svg">'
            f'<rect x="0" y="0" width="{width}" height="120" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>'
            f'<text x="{width // 2}" y="66" text-anchor="middle" fill="#64748b" font-size="14">'
            f'{_esc(t["no_data"])}</text></svg>'
        )

    pad_left = 58
    pad_right = 28
    pad_top = 60
    pad_bottom = 48
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    xs = [p[0] for p in parsed]
    xmin, xmax = min(xs), max(xs)
    xspan = xmax - xmin

    def sx(val: float) -> float:
        if xspan <= 0:
            return pad_left + plot_w / 2.0
        return pad_left + ((val - xmin) / xspan) * plot_w

    def sy(val: float) -> float:
        clamped = max(0.0, min(1.0, val))
        return pad_top + (1.0 - clamped) * plot_h

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
        f'aria-label="{_esc(t["chart_load_title"])}" xmlns="http://www.w3.org/2000/svg">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="#ffffff" stroke="#e2e8f0"/>',
        f'<text x="16" y="24" fill="#0f172a" font-size="14" font-weight="600">'
        f'{_esc(t["chart_load_title"])}</text>',
    ]

    # Y grid
    for tick in (0, 25, 50, 75, 100):
        y = sy(tick / 100.0)
        parts.append(
            f'<line x1="{pad_left}" y1="{y:.1f}" x2="{pad_left + plot_w}" y2="{y:.1f}" '
            f'stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_left - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'fill="#64748b" font-size="11">{tick}%</text>'
        )

    # X ticks
    for xval in sorted(set(xs)):
        x = sx(xval)
        parts.append(
            f'<line x1="{x:.1f}" y1="{pad_top + plot_h}" x2="{x:.1f}" y2="{pad_top + plot_h + 4}" '
            f'stroke="#94a3b8" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{pad_top + plot_h + 19}" text-anchor="middle" '
            f'fill="#64748b" font-size="11">{xval:.0f}</text>'
        )

    # Axis titles
    parts.append(
        f'<text x="{pad_left + plot_w / 2.0:.1f}" y="{height - 10}" text-anchor="middle" '
        f'fill="#475569" font-size="11" font-weight="600">{_esc(t["axis_orders_day"])}</text>'
    )
    parts.append(
        f'<text x="16" y="{pad_top + plot_h / 2.0:.1f}" text-anchor="middle" '
        f'fill="#475569" font-size="11" font-weight="600" '
        f'transform="rotate(-90 16 {pad_top + plot_h / 2.0:.1f})">{_esc(t["axis_on_time"])}</text>'
    )

    # 95% SLA dashed horizontal line
    sla_y = sy(SLA_THRESHOLD)
    parts.append(
        f'<line x1="{pad_left}" y1="{sla_y:.1f}" x2="{pad_left + plot_w}" y2="{sla_y:.1f}" '
        f'stroke="#dc2626" stroke-width="1.5" stroke-dasharray="6,4"/>'
    )

    # Baseline and Optimized series
    base_pts = [(sx(x), sy(yb)) for x, yb, _ in parsed if yb is not None]
    opt_pts = [(sx(x), sy(yo)) for x, _, yo in parsed if yo is not None]

    if len(base_pts) >= 2:
        d_base = " ".join(f"{px:.1f},{py:.1f}" for px, py in base_pts)
        parts.append(
            f'<polyline fill="none" stroke="#64748b" stroke-width="2.5" points="{d_base}"/>'
        )
    for px, py in base_pts:
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="#64748b"/>')

    if len(opt_pts) >= 2:
        d_opt = " ".join(f"{px:.1f},{py:.1f}" for px, py in opt_pts)
        parts.append(
            f'<polyline fill="none" stroke="#0f766e" stroke-width="2.75" points="{d_opt}"/>'
        )
    for px, py in opt_pts:
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="#0f766e"/>')

    # Legend (own row below title to avoid overlap across EN/TR)
    lx = pad_left
    ly = 42
    parts.extend(
        [
            f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 18}" y2="{ly - 4}" stroke="#64748b" stroke-width="2.5"/>',
            f'<text x="{lx + 24}" y="{ly}" fill="#334155" font-size="11">{_esc(t["legend_baseline"])}</text>',
            f'<line x1="{lx + 135}" y1="{ly - 4}" x2="{lx + 153}" y2="{ly - 4}" stroke="#0f766e" stroke-width="2.75"/>',
            f'<text x="{lx + 159}" y="{ly}" fill="#334155" font-size="11">{_esc(t["legend_optimized"])}</text>',
            f'<line x1="{lx + 255}" y1="{ly - 4}" x2="{lx + 273}" y2="{ly - 4}" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="4,3"/>',
            f'<text x="{lx + 279}" y="{ly}" fill="#dc2626" font-size="11">{_esc(t["legend_sla"])}</text>',
        ]
    )

    parts.append("</svg>")
    return "\n".join(parts)


def _html_table(rows: list[dict[str, Any]], empty_text: str, columns: list[str] | None = None) -> str:
    if not rows:
        return f'<p class="empty-note">{_esc(empty_text)}</p>'
    cols = columns or list(rows[0].keys())
    thead = "".join(f"<th>{_esc(c)}</th>" for c in cols)
    body_rows = []
    for row in rows:
        cells = "".join(f"<td>{_esc(_fmt_cell(row.get(c), c))}</td>" for c in cols)
        body_rows.append(f"<tr>{cells}</tr>")
    return f'<div class="table-wrap"><table><thead><tr>{thead}</tr></thead><tbody>{"".join(body_rows)}</tbody></table></div>'


def _metric_card(label: str, value: str, sub: str = "", accent: bool = False) -> str:
    cls = "card card-accent" if accent else "card"
    sub_html = f'<div class="card-sub">{_esc(sub)}</div>' if sub else ""
    return (
        f'<div class="{cls}">'
        f'<div class="card-label">{_esc(label)}</div>'
        f'<div class="card-value">{_esc(value)}</div>'
        f"{sub_html}</div>"
    )


def render_executive_html(data: dict[str, Any], *, lang: str = "en") -> str:
    """Render a standalone, print-ready bilingual HTML report with inline CSS & SVG charts."""
    lang = _validate_lang(lang)
    t = _LABELS[lang]
    hl = data.get("headline") or {}
    roi = data.get("roi") or {}
    ablation = data.get("ablation") or {}
    ab_summary = ablation.get("summary") or []
    ab_deltas = ablation.get("deltas") or []
    load_curve = data.get("load_curve") or []
    stress = data.get("stress") or []
    phase3 = data.get("phase3") or {}
    phase5 = data.get("phase5") or {}
    phase6 = data.get("phase6") or {}

    cap_sub = (
        f"{_fmt_num(hl.get('baseline_capacity_ceiling_orders_per_day'), 0)} → "
        f"{_fmt_num(hl.get('optimized_capacity_ceiling_orders_per_day'), 0)}"
    )
    headline_cards = "".join(
        [
            _metric_card(
                t["kpi_opt_ot"],
                _fmt_pct(hl.get("optimized_on_time_rate")),
                f"{_fmt_signed_pp(hl.get('delta_on_time_pp'))} {t['vs_baseline']}",
                accent=True,
            ),
            _metric_card(
                t["kpi_base_ot"],
                _fmt_pct(hl.get("baseline_on_time_rate")),
                f"{_fmt_num(hl.get('baseline_missed_pct'), 2, '%')} {t['sub_missed']}",
            ),
            _metric_card(
                t["kpi_missed_red"],
                _fmt_num(hl.get("missed_reduction_pct"), 1, "%"),
                f"{_fmt_num(hl.get('baseline_missed_pct'), 2, '%')} → {_fmt_num(hl.get('optimized_missed_pct'), 2, '%')}",
            ),
            _metric_card(
                t["kpi_walk_dist"],
                _fmt_num(hl.get("optimized_distance_per_line_m"), 2, " m"),
                f"{_fmt_num(hl.get('distance_relative_pct'), 1, '%')} {t['vs_baseline']}",
            ),
            _metric_card(
                t["kpi_cap_ceiling"],
                _fmt_num(hl.get("capacity_gain_pct"), 1, "%"),
                cap_sub,
            ),
        ]
    )

    roi_cards = "".join(
        [
            _metric_card(t["roi_net_value"], _fmt_currency(roi.get("net_annual_value")), accent=True),
            _metric_card(t["roi_sla_savings"], _fmt_currency(roi.get("annual_sla_savings"))),
            _metric_card(t["roi_misses_avoided"], _fmt_num(roi.get("annual_misses_avoided"), 0)),
            _metric_card(
                t["roi_cap_labor"],
                _fmt_currency(roi.get("capacity_avoided_labor_value")),
                f"{_fmt_num(roi.get('equivalent_pickers_saved'), 2)} FTE",
            ),
            _metric_card(
                t["roi_annual_orders"],
                _fmt_num(roi.get("annual_orders"), 0),
                f"{_fmt_num(hl.get('orders_per_day'), 0)} {t['sub_per_day']}",
            ),
        ]
    )

    ablation_svg = _render_ablation_svg(ab_summary, t)
    load_curve_svg = _render_load_curve_svg(load_curve, t)

    ab_cols = (
        [
            c
            for c in [
                "scenario",
                "on_time_rate_mean",
                "on_time_rate_std",
                "distance_per_line_m_mean",
                "total_distance_km_mean",
                "picker_utilisation_mean",
                "orders_rolled_mean",
            ]
            if c in ab_summary[0]
        ]
        if ab_summary
        else None
    )

    phase6_html = ""
    if phase6.get("bottleneck_remediation") or phase6.get("b2c_vs_b2b_study"):
        p6_parts = [f'<section><h2>{_esc(t["sec_phase6"])}</h2>']
        if phase6.get("bottleneck_remediation"):
            p6_parts.append(f'<h3>{_esc(t["sub_bottleneck"])}</h3>')
            p6_parts.append(_html_table(phase6["bottleneck_remediation"], t["no_data"]))
        if phase6.get("b2c_vs_b2b_study"):
            p6_parts.append(f'<h3>{_esc(t["sub_b2c_b2b"])}</h3>')
            p6_parts.append(_html_table(phase6["b2c_vs_b2b_study"], t["no_data"]))
        p6_parts.append("</section>")
        phase6_html = "\n".join(p6_parts)

    css = """
    :root {
      --bg: #f8fafc;
      --surface: #ffffff;
      --ink: #0f172a;
      --muted: #475569;
      --border: #e2e8f0;
      --accent: #0f766e;
      --accent-soft: #f0fdfa;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 24px;
      background: var(--bg);
      color: var(--ink);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      font-size: 14px;
      line-height: 1.5;
    }
    .container { max-width: 1040px; margin: 0 auto; }
    header {
      background: var(--surface);
      border: 1px solid var(--border);
      border-top: 4px solid var(--accent);
      border-radius: 10px;
      padding: 24px 28px;
      margin-bottom: 20px;
    }
    header h1 { margin: 0 0 6px; font-size: 24px; letter-spacing: -0.02em; }
    header .subtitle { margin: 0 0 12px; color: var(--muted); font-size: 15px; }
    .meta { display: flex; gap: 18px; flex-wrap: wrap; color: var(--muted); font-size: 12px; }
    section {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 20px 24px;
      margin-bottom: 18px;
      break-inside: avoid;
    }
    h2 {
      margin: 0 0 14px;
      font-size: 17px;
      color: var(--ink);
      border-bottom: 1px solid var(--border);
      padding-bottom: 8px;
    }
    h3 { margin: 16px 0 8px; font-size: 14px; color: var(--muted); }
    .cards {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 12px;
    }
    .card {
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px 14px;
      background: #ffffff;
    }
    .card-accent {
      border-color: #99f6e4;
      background: var(--accent-soft);
    }
    .card-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }
    .card-value { font-size: 22px; font-weight: 700; margin-top: 4px; color: var(--ink); }
    .card-accent .card-value { color: var(--accent); }
    .card-sub { font-size: 11px; color: var(--muted); margin-top: 3px; }
    .chart-box { margin: 12px 0; break-inside: avoid; }
    .table-wrap { overflow-x: auto; margin-top: 8px; }
    table { width: 100%; border-collapse: collapse; font-size: 12px; }
    th, td {
      padding: 7px 9px;
      border-bottom: 1px solid var(--border);
      text-align: left;
      white-space: nowrap;
    }
    th { background: #f1f5f9; color: #334155; font-weight: 600; }
    tr:last-child td { border-bottom: none; }
    .empty-note { color: var(--muted); font-style: italic; margin: 6px 0; }
    footer {
      text-align: center;
      color: var(--muted);
      font-size: 12px;
      padding: 12px 0 4px;
    }
    @media print {
      @page { margin: 14mm; }
      body { background: #ffffff; padding: 0; font-size: 11px; }
      .container { max-width: none; }
      section, header { border: 1px solid #cbd5e1; box-shadow: none; break-inside: avoid; margin-bottom: 12px; }
      .card-accent { background: #f8fafc !important; }
      .table-wrap { overflow: visible; }
    }
    """

    return f"""<!DOCTYPE html>
<html lang="{_esc(lang)}">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{_esc(t["title"])}</title>
  <style>{css}</style>
</head>
<body>
  <div class="container">
    <header>
      <h1>{_esc(t["title"])}</h1>
      <p class="subtitle">{_esc(t["subtitle"])}</p>
      <div class="meta">
        <span><strong>{_esc(t["version"])}:</strong> {_esc(data.get("version", REPORT_VERSION))}</span>
        <span><strong>{_esc(t["generated"])}:</strong> {_esc(data.get("generated_at", "—"))}</span>
      </div>
    </header>

    <section>
      <h2>{_esc(t["sec_headline"])}</h2>
      <div class="cards">{headline_cards}</div>
    </section>

    <section>
      <h2>{_esc(t["sec_roi"])}</h2>
      <div class="cards">{roi_cards}</div>
    </section>

    <section>
      <h2>{_esc(t["sec_ablation"])}</h2>
      <div class="chart-box">{ablation_svg}</div>
      {_html_table(ab_summary, t["no_data"], ab_cols)}
      {f'<h3>{_esc(t["sub_deltas"])}</h3>{_html_table(ab_deltas, t["no_data"])}' if ab_deltas else ""}
    </section>

    <section>
      <h2>{_esc(t["sec_load_curve"])}</h2>
      <div class="chart-box">{load_curve_svg}</div>
      {_html_table(load_curve, t["no_data"])}
    </section>

    <section>
      <h2>{_esc(t["sec_stress"])}</h2>
      {_html_table(stress, t["no_data"])}
    </section>

    <section>
      <h2>{_esc(t["sec_phase3"])}</h2>
      <h3>{_esc(t["sub_loading"])}</h3>
      {_html_table(phase3.get("loading_study") or [], t["no_data"])}
      <h3>{_esc(t["sub_slotting"])}</h3>
      {_html_table(phase3.get("slotting_study") or [], t["no_data"])}
      <h3>{_esc(t["sub_ml3"])}</h3>
      {_html_table(phase3.get("ml3_study_e2e") or [], t["no_data"])}
    </section>

    <section>
      <h2>{_esc(t["sec_phase5"])}</h2>
      <h3>{_esc(t["sub_routing"])}</h3>
      {_html_table(phase5.get("routing_benchmark") or [], t["no_data"])}
      <h3>{_esc(t["sub_reslotting"])}</h3>
      {_html_table(phase5.get("reslotting_study") or [], t["no_data"])}
      <h3>{_esc(t["sub_operations"])}</h3>
      {_html_table(phase5.get("operations_study") or [], t["no_data"])}
    </section>

    {phase6_html}

    <footer>{_esc(t["footer"])}</footer>
  </div>
</body>
</html>
"""


def _resolve_format(output_path: Path, fmt: str | None) -> str:
    if fmt is not None:
        normalized = fmt.lower().lstrip(".")
    else:
        normalized = output_path.suffix.lower().lstrip(".")
    if normalized not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported report format {fmt or output_path.suffix!r}; "
            f"expected one of {SUPPORTED_FORMATS}."
        )
    return normalized


def export_executive_report(
    output_path: Path | str,
    *,
    reports_dir: Path | str = REPORTS_DIR,
    lang: str = "en",
    fmt: str | None = None,
) -> Path:
    """Build and write an executive report in HTML, Markdown, or JSON format."""
    _validate_lang(lang)
    out = Path(output_path)
    resolved_fmt = _resolve_format(out, fmt)
    data = build_executive_report_data(reports_dir=reports_dir)

    if resolved_fmt == "html":
        content = render_executive_html(data, lang=lang)
    elif resolved_fmt == "md":
        content = render_executive_markdown(data, lang=lang)
    else:
        content = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="utf-8")
    return out


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export a bilingual, offline executive report from simulation CSV artifacts."
    )
    parser.add_argument(
        "--out",
        default=str(REPORTS_DIR / "executive_report.html"),
        help="Destination file path (.html, .md, or .json).",
    )
    parser.add_argument(
        "--reports-dir",
        default=str(REPORTS_DIR),
        help="Directory containing experiment CSV reports.",
    )
    parser.add_argument(
        "--lang",
        choices=["en", "tr"],
        default="en",
        help="Report language (en or tr).",
    )
    parser.add_argument(
        "--format",
        dest="fmt",
        choices=["html", "md", "json"],
        default=None,
        help="Explicit output format (inferred from --out extension if omitted).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for generating executive reports."""
    args = _build_parser().parse_args(argv)
    written = export_executive_report(
        args.out,
        reports_dir=args.reports_dir,
        lang=args.lang,
        fmt=args.fmt,
    )
    print(f"Executive report written to {written}")


if __name__ == "__main__":
    main()
