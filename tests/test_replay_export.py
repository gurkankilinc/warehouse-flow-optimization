"""Tests for Package F (3D replay tracks, view-space geometry, and HTML export)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from src.replay.events import read_events
from src.replay.export import (
    GEOMETRY_NOTE,
    build_replay_bundle,
    export_replay_html,
    write_replay_json,
)
from src.replay.tracks import build_tracks, build_view_y_mapper, rack_boxes_view_space

FIXTURE = Path(__file__).parent / "fixtures" / "replay_mini"


@pytest.fixture(scope="module")
def fixture_data():
    layout = json.loads((FIXTURE / "layout.json").read_text(encoding="utf-8"))
    events = read_events(FIXTURE / "events.jsonl")
    meta = json.loads((FIXTURE / "run_meta.json").read_text(encoding="utf-8"))
    return events, layout, meta


def test_replay_bundle_is_deterministic(fixture_data, tmp_path):
    events, layout, meta = fixture_data
    b1 = build_replay_bundle(events, layout, meta)
    b2 = build_replay_bundle(events, layout, meta)

    p1 = write_replay_json(b1, tmp_path / "r1.json")
    p2 = write_replay_json(b2, tmp_path / "r2.json")
    assert p1.read_text(encoding="utf-8") == p2.read_text(encoding="utf-8")


def test_view_y_is_monotone_and_continuous(fixture_data):
    _, layout, _ = fixture_data
    view_y = build_view_y_mapper(layout)
    ys = np.linspace(0.0, 12.0, 241)
    mapped = np.array([view_y(float(y)) for y in ys])

    # Strictly increasing (monotone)
    diffs = np.diff(mapped)
    assert np.all(diffs > 0)

    # Continuity: small step in y never causes a jump in view_y
    assert np.max(diffs) < 0.25


def test_track_distances_match_wo_distance_before_view_map(fixture_data):
    events, layout, _ = fixture_data
    tracks = build_tracks(events, layout)
    assert tracks

    starts = events[events["type"] == "WO_STARTED"]
    for row in starts.itertuples(index=False):
        actor = str(row.actor_id)
        wo_id = str(row.wo_id)
        expected_dist = float(json.loads(row.extra)["distance_m"])
        actual_dist = tracks[actor]["wo_distances_m"][wo_id]
        assert actual_dist == pytest.approx(expected_dist, abs=0.05)


def test_no_track_point_lies_inside_a_rack(fixture_data):
    events, layout, _ = fixture_data
    view_y = build_view_y_mapper(layout)
    boxes = rack_boxes_view_space(layout, view_y)
    tracks = build_tracks(events, layout)

    for tr in tracks.values():
        for kf in tr["keyframes"]:
            x, y = kf["x"], kf["y"]
            for x0, x1, y0, y1 in boxes:
                inside = (x0 + 1e-6 < x < x1 - 1e-6) and (y0 + 1e-6 < y < y1 - 1e-6)
                assert not inside, f"Track point ({x}, {y}) inside rack ({x0}, {x1}, {y0}, {y1})"


def test_html_viewer_is_offline_and_contains_disclaimer(fixture_data, tmp_path):
    events, layout, meta = fixture_data
    bundle = build_replay_bundle(events, layout, meta)
    html_path = export_replay_html(bundle, tmp_path / "replay.html")

    text = html_path.read_text(encoding="utf-8")
    assert GEOMETRY_NOTE in text
    assert not re.search(r"<script[^>]+src=", text, re.IGNORECASE)
    assert not re.search(r"<link[^>]+href=['\"]https?://", text, re.IGNORECASE)
    assert "ORD0001" not in text or '"pick_tasks":18' in text
