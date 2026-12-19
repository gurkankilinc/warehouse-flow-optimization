"""Tests for Phase 6 (v1.0.0) 3D Digital Twin v2: aisle heat, order inspector, comparison viewer."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from src.replay.events import read_events
from src.replay.export import (
    GEOMETRY_NOTE,
    build_replay_bundle,
    export_comparison_replay_html,
    main as export_main,
    render_comparison_replay_html,
    render_replay_html,
)

FIXTURE = Path(__file__).parent / "fixtures" / "replay_mini"

_EXT_SCRIPT_RE = re.compile(r"<script[^>]+src=", re.IGNORECASE)
_EXT_LINK_RE = re.compile(r"<link[^>]+href=['\"]https?://", re.IGNORECASE)


@pytest.fixture(scope="module")
def fixture_data():
    layout = json.loads((FIXTURE / "layout.json").read_text(encoding="utf-8"))
    events = read_events(FIXTURE / "events.jsonl")
    meta = json.loads((FIXTURE / "run_meta.json").read_text(encoding="utf-8"))
    return events, layout, meta


def test_bundle_aisle_heat_and_orders_and_backwards_compat(fixture_data):
    events, layout, meta = fixture_data
    bundle = build_replay_bundle(events, layout, meta)

    # Backwards compatibility
    for key in (
        "schema_version",
        "meta",
        "geometry_note",
        "t_min",
        "t_max",
        "layout",
        "bin_pick_events",
        "tracks",
        "trucks",
        "staging_series",
        "misses",
        "kpis",
    ):
        assert key in bundle
    assert bundle["kpis"]["pick_tasks"] == 18

    # Aisle heat
    aisle_heat = bundle["aisle_heat"]
    assert aisle_heat
    aisle_ids = [row["aisle"] for row in aisle_heat]
    assert aisle_ids == sorted(aisle_ids)
    assert len(aisle_ids) == len(set(aisle_ids))
    required_ah = {"aisle", "x", "y_min", "y_max", "total_picks", "intensity"}
    for row in aisle_heat:
        assert required_ah <= set(row.keys())
        assert row["y_min"] <= row["y_max"]
        assert 0.0 <= row["intensity"] <= 1.0
    assert sum(row["total_picks"] for row in aisle_heat) == 18
    assert max(row["intensity"] for row in aisle_heat) == pytest.approx(1.0)

    # Orders summary
    orders = bundle["orders"]
    order_ids = [o["order_id"] for o in orders]
    assert order_ids == sorted(order_ids)
    assert order_ids == [f"ORD{i:04d}" for i in range(1, 10)]
    n_bins = len(bundle["layout"]["bins"])
    required_ord = {
        "order_id",
        "tu_id",
        "created_s",
        "staged_s",
        "loaded_s",
        "shipped_s",
        "missed_s",
        "miss_cause",
        "wo_ids",
        "bin_indices",
    }
    by_id = {o["order_id"]: o for o in orders}
    for o in orders:
        assert required_ord <= set(o.keys())
        assert o["created_s"] is not None
        assert o["staged_s"] is not None
        assert o["wo_ids"]
        assert o["bin_indices"]
        assert all(0 <= idx < n_bins for idx in o["bin_indices"])

    # Rolled-over order ORD0007
    ord7 = by_id["ORD0007"]
    assert ord7["missed_s"] == pytest.approx(14400.0)
    assert ord7["miss_cause"] == "PICKING"
    assert ord7["shipped_s"] == pytest.approx(28800.0)
    assert ord7["tu_id"] == "TRK0002"

    # Never-shipped order ORD0009
    ord9 = by_id["ORD0009"]
    assert ord9["shipped_s"] is None
    assert ord9["missed_s"] == pytest.approx(28800.0)
    assert ord9["miss_cause"] == "PICKING"


def test_render_replay_html_v2_controls_and_offline(fixture_data):
    events, layout, meta = fixture_data
    bundle = build_replay_bundle(events, layout, meta)
    html = render_replay_html(bundle)

    assert "chk-aisle-heat" in html
    assert "inspect-order" in html
    assert "inspect-truck" in html
    assert "inspect-details" in html
    assert GEOMETRY_NOTE in html
    assert not _EXT_SCRIPT_RE.search(html)
    assert not _EXT_LINK_RE.search(html)


def test_render_and_export_comparison_replay_html(fixture_data, tmp_path):
    events, layout, meta = fixture_data
    left = build_replay_bundle(events, layout, dict(meta, run_id="base_run"))
    right = build_replay_bundle(events, layout, dict(meta, run_id="opt_run"))

    html = render_comparison_replay_html(
        left,
        right,
        left_label="Base Label",
        right_label="Opt Label",
    )
    assert "canvas-left" in html
    assert "canvas-right" in html
    assert "Base Label" in html
    assert "Opt Label" in html
    assert "chk-aisle-heat" in html
    assert GEOMETRY_NOTE in html
    assert not _EXT_SCRIPT_RE.search(html)
    assert not _EXT_LINK_RE.search(html)

    # Embedded JSON payload parses cleanly
    m = re.search(
        r'<script id="compare-data" type="application/json">(.*?)</script>',
        html,
        re.DOTALL,
    )
    assert m is not None
    embedded = json.loads(m.group(1))
    assert embedded["left_label"] == "Base Label"
    assert embedded["right_label"] == "Opt Label"
    assert embedded["geometry_note"] == GEOMETRY_NOTE
    assert embedded["t_min"] == min(left["t_min"], right["t_min"])
    assert embedded["t_max"] == max(left["t_max"], right["t_max"])
    assert embedded["left"]["kpis"]["pick_tasks"] == 18
    assert embedded["right"]["kpis"]["pick_tasks"] == 18

    # Export writes file cleanly
    out_path = export_comparison_replay_html(
        left,
        right,
        tmp_path / "cmp.html",
        left_label="Baseline",
        right_label="Optimised",
    )
    assert out_path.exists()
    assert out_path.read_text(encoding="utf-8")

    # Missing placeholder raises ValueError
    bad_tpl = tmp_path / "bad.html"
    bad_tpl.write_text("<html><body>No placeholder</body></html>", encoding="utf-8")
    with pytest.raises(ValueError, match="__COMPARE_BUNDLE_JSON__"):
        render_comparison_replay_html(left, right, template_path=bad_tpl)


def test_cli_compare_writes_compare_replay_html(tmp_path):
    export_main(
        [
            str(FIXTURE),
            "--out",
            str(tmp_path),
            "--compare",
            str(FIXTURE),
            "--left-label",
            "BaselineV1",
            "--right-label",
            "OptimisedV2",
        ]
    )

    assert (tmp_path / "replay.json").exists()
    assert (tmp_path / "replay.html").exists()
    cmp_path = tmp_path / "compare_replay.html"
    assert cmp_path.exists()

    text = cmp_path.read_text(encoding="utf-8")
    assert "canvas-left" in text
    assert "canvas-right" in text
    assert "BaselineV1" in text
    assert "OptimisedV2" in text
    assert GEOMETRY_NOTE in text
    assert not _EXT_SCRIPT_RE.search(text)
    assert not _EXT_LINK_RE.search(text)
