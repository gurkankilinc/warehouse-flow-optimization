"""Tests for Phase 6 executive reporting module (src.reporting)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from config import REPORTS_DIR
from src.reporting import (
    build_executive_report_data,
    export_executive_report,
    render_executive_html,
    render_executive_markdown,
)
from src.reporting.executive import main


EXPECTED_TOP_KEYS = {
    "generated_at",
    "version",
    "headline",
    "roi",
    "ablation",
    "stress",
    "load_curve",
    "phase3",
    "phase5",
    "phase6",
}


def test_build_data_from_real_reports_dir() -> None:
    data = build_executive_report_data(REPORTS_DIR)
    assert EXPECTED_TOP_KEYS.issubset(data.keys())
    assert data["version"] == "1.0.0"

    # Must be strictly JSON-serializable with no NaN/Inf
    serialized = json.dumps(data, allow_nan=False)
    roundtrip = json.loads(serialized)
    assert roundtrip["version"] == "1.0.0"

    hl = data["headline"]
    assert hl["has_scenario_data"] is True
    assert hl["has_load_curve"] is True
    assert 0.0 < hl["baseline_on_time_rate"] < 1.0
    assert 0.0 < hl["optimized_on_time_rate"] <= 1.0
    assert hl["optimized_on_time_rate"] > hl["baseline_on_time_rate"]
    assert hl["baseline_capacity_ceiling_orders_per_day"] == 175.0
    assert hl["optimized_capacity_ceiling_orders_per_day"] == 250.0
    assert hl["capacity_gain_pct"] > 0.0

    assert data["roi"]["annual_orders"] == 60000.0
    assert data["roi"]["net_annual_value"] > 0.0
    assert len(data["ablation"]["summary"]) >= 2
    assert len(data["stress"]) >= 1
    assert len(data["load_curve"]) >= 2
    assert len(data["phase3"]["loading_study"]) >= 1
    assert len(data["phase5"]["routing_benchmark"]) >= 1


def test_build_data_and_render_empty_reports_dir(tmp_path: Path) -> None:
    data = build_executive_report_data(tmp_path)
    assert EXPECTED_TOP_KEYS.issubset(data.keys())
    assert data["headline"]["has_scenario_data"] is False
    assert data["headline"]["has_load_curve"] is False
    assert data["headline"]["baseline_on_time_rate"] is None
    assert data["headline"]["optimized_on_time_rate"] is None

    # Strictly JSON-serializable even when empty
    json.dumps(data, allow_nan=False)

    # Rendering empty data must succeed without ZeroDivisionError
    md = render_executive_markdown(data, lang="en")
    assert "No data available" in md
    html_out = render_executive_html(data, lang="en")
    assert "<svg" in html_out
    assert "No data available" in html_out


def test_render_bilingual_markdown_and_html() -> None:
    data = build_executive_report_data(REPORTS_DIR)

    md_en = render_executive_markdown(data, lang="en")
    md_tr = render_executive_markdown(data, lang="tr")
    assert "Executive Report" in md_en
    assert "Yönetici Raporu" in md_tr
    assert "annual" in md_en.lower()
    assert "yıllık" in md_tr.lower()

    for lang, expected_title in [
        ("en", "Executive Report"),
        ("tr", "Yönetici Raporu"),
    ]:
        doc = render_executive_html(data, lang=lang)
        assert f'<html lang="{lang}">' in doc
        assert expected_title in doc
        assert "@media print" in doc
        # Two inline SVG charts
        assert doc.count("<svg") >= 2
        # Zero external dependencies
        lower = doc.lower()
        assert "<script src=" not in lower
        assert '<link href="http' not in lower
        assert "cdn." not in lower


def test_optional_phase6_tables_rendered_when_present(tmp_path: Path) -> None:
    (tmp_path / "bottleneck_remediation.csv").write_text(
        "remediation,on_time_rate,delta\nadd_picker,0.985,0.01\n",
        encoding="utf-8",
    )
    (tmp_path / "b2c_vs_b2b_study.csv").write_text(
        "segment,on_time_rate,lines_per_order\nb2c,0.98,1.8\nb2b,0.96,8.4\n",
        encoding="utf-8",
    )
    data = build_executive_report_data(tmp_path)
    assert len(data["phase6"]["bottleneck_remediation"]) == 1
    assert len(data["phase6"]["b2c_vs_b2b_study"]) == 2

    md = render_executive_markdown(data, lang="en")
    assert "add_picker" in md
    assert "b2b" in md

    html_out = render_executive_html(data, lang="en")
    assert "add_picker" in html_out
    assert "b2c" in html_out


def test_html_escapes_untrusted_strings(tmp_path: Path) -> None:
    (tmp_path / "stress_summary.csv").write_text(
        "condition,baseline,optimized,delta,ci95_low,ci95_high,holds_up\n"
        "<script>alert(1)</script>,0.5,0.9,0.4,0.3,0.5,True\n",
        encoding="utf-8",
    )
    data = build_executive_report_data(tmp_path)
    doc = render_executive_html(data, lang="en")
    assert "<script>alert(1)</script>" not in doc
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in doc


def test_export_all_formats_and_validation(tmp_path: Path) -> None:
    html_path = export_executive_report(
        tmp_path / "out.html", reports_dir=REPORTS_DIR, lang="en"
    )
    assert html_path.is_file()
    assert "<svg" in html_path.read_text(encoding="utf-8")

    md_path = export_executive_report(
        tmp_path / "out.md", reports_dir=REPORTS_DIR, lang="tr"
    )
    assert md_path.is_file()
    assert "Yönetici Raporu" in md_path.read_text(encoding="utf-8")

    json_path = export_executive_report(
        tmp_path / "out.json", reports_dir=REPORTS_DIR, lang="en"
    )
    assert json_path.is_file()
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["version"] == "1.0.0"

    # Explicit fmt overrides suffix
    override_path = export_executive_report(
        tmp_path / "report.txt", reports_dir=REPORTS_DIR, lang="en", fmt="json"
    )
    assert json.loads(override_path.read_text(encoding="utf-8"))["version"] == "1.0.0"

    with pytest.raises(ValueError):
        render_executive_markdown(parsed, lang="de")
    with pytest.raises(ValueError):
        render_executive_html(parsed, lang="fr")
    with pytest.raises(ValueError):
        export_executive_report(tmp_path / "bad.html", lang="es")
    with pytest.raises(ValueError):
        export_executive_report(tmp_path / "bad.pdf", lang="en")
    with pytest.raises(ValueError):
        export_executive_report(tmp_path / "bad.html", lang="en", fmt="xml")


def test_cli_main_and_help(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "--out" in help_text
    assert "--reports-dir" in help_text
    assert "--lang" in help_text
    assert "--format" in help_text

    out_file = tmp_path / "cli_report.html"
    main(
        [
            "--out",
            str(out_file),
            "--reports-dir",
            str(REPORTS_DIR),
            "--lang",
            "tr",
            "--format",
            "html",
        ]
    )
    assert out_file.is_file()
    text = out_file.read_text(encoding="utf-8")
    assert "Yönetici Raporu" in text
    assert text.count("<svg") >= 2


def test_no_streamlit_imported() -> None:
    build_executive_report_data(REPORTS_DIR)
    assert "streamlit" not in sys.modules
