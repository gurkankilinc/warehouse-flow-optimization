"""View-space geometry mapping and resource track reconstruction for 3D replay."""

from __future__ import annotations

import json
from typing import Any, Callable, Sequence

import pandas as pd

__all__ = [
    "build_view_y_mapper",
    "expand_leg",
    "polyline_length",
    "rack_boxes_view_space",
    "build_tracks",
]

_EPS = 1e-9


def build_view_y_mapper(layout: dict[str, Any]) -> Callable[[float], float]:
    """Return a monotone, continuous ``view_y(y)`` map that opens interior cross-aisle gaps.

    Contract Section 4.2: bays run continuously across the middle cross aisle in
    simulation space; the 3D viewer opens a gap of ``g = visual.cross_aisle_width``
    so pickers visibly walk through a corridor instead of through racking.
    """
    bins = layout.get("bins", [])
    bin_ys = sorted({float(b["y"]) for b in bins})
    if not bin_ys:
        return lambda y: float(y)

    y_min, y_max = bin_ys[0], bin_ys[-1]
    g = float(layout.get("visual", {}).get("cross_aisle_width", 2.4))

    interior: list[tuple[float, float, float]] = []
    for ca in layout.get("cross_aisles", []):
        cy = float(ca["y"])
        if y_min + _EPS < cy < y_max - _EPS:
            below = [y for y in bin_ys if y < cy - _EPS]
            above = [y for y in bin_ys if y > cy + _EPS]
            if below and above:
                interior.append((max(below), min(above), g))

    def view_y(y: float) -> float:
        yv = float(y)
        shift = 0.0
        for y_lo, y_hi, gap in interior:
            if yv <= y_lo:
                shift -= 0.5 * gap
            elif yv >= y_hi:
                shift += 0.5 * gap
            else:
                frac = (yv - y_lo) / (y_hi - y_lo)
                shift += -0.5 * gap + gap * frac
        return yv + shift

    return view_y


def expand_leg(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    cross_aisle_ys: Sequence[float],
) -> list[tuple[float, float]]:
    """Expand a single stop-to-stop leg into aisle/cross-aisle segments."""
    p1 = (float(x1), float(y1))
    p2 = (float(x2), float(y2))
    if abs(p1[0] - p2[0]) <= _EPS:
        return [p1] if abs(p1[1] - p2[1]) <= _EPS else [p1, p2]

    best_c = min(
        (float(c) for c in cross_aisle_ys),
        key=lambda c: abs(p1[1] - c) + abs(p2[1] - c),
    )
    pts = [p1, (p1[0], best_c), (p2[0], best_c), p2]
    deduped: list[tuple[float, float]] = [pts[0]]
    for pt in pts[1:]:
        if abs(pt[0] - deduped[-1][0]) > _EPS or abs(pt[1] - deduped[-1][1]) > _EPS:
            deduped.append(pt)
    return deduped


def polyline_length(points: Sequence[tuple[float, float]]) -> float:
    """Euclidean length of a 2D polyline."""
    total = 0.0
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        total += float(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5)
    return total


def rack_boxes_view_space(
    layout: dict[str, Any],
    view_y_fn: Callable[[float], float] | None = None,
) -> list[tuple[float, float, float, float]]:
    """Return ``(x_min, x_max, y_min, y_max)`` for every rack column in view space."""
    view_y_fn = view_y_fn or build_view_y_mapper(layout)
    visual = layout.get("visual", {})
    side_offset = float(visual.get("side_offset", 0.9))
    rack_depth = float(visual.get("rack_depth", 1.0))
    bin_width = float(visual.get("bin_width", 1.1))

    seen: set[tuple[int, int, str]] = set()
    boxes: list[tuple[float, float, float, float]] = []
    for b in layout.get("bins", []):
        key = (int(b["aisle"]), int(b["bay"]), str(b["side"]))
        if key in seen:
            continue
        seen.add(key)
        cx = float(b["x"]) + (-side_offset if b["side"] == "L" else side_offset)
        cy = view_y_fn(float(b["y"]))
        boxes.append(
            (
                cx - 0.5 * rack_depth,
                cx + 0.5 * rack_depth,
                cy - 0.5 * bin_width,
                cy + 0.5 * bin_width,
            )
        )
    return boxes


def _leg_waypoints_with_times(
    points: list[tuple[float, float]],
    t_start: float,
    t_end: float,
) -> list[tuple[float, float, float]]:
    if len(points) == 1:
        return [(t_end, points[0][0], points[0][1])]
    total_len = polyline_length(points)
    out: list[tuple[float, float, float]] = [(t_start, points[0][0], points[0][1])]
    cum = 0.0
    dt = max(t_end - t_start, 0.0)
    for p_prev, p_curr in zip(points, points[1:]):
        seg = ((p_curr[0] - p_prev[0]) ** 2 + (p_curr[1] - p_prev[1]) ** 2) ** 0.5
        cum += seg
        frac = cum / total_len if total_len > _EPS else 1.0
        out.append((t_start + dt * frac, p_curr[0], p_curr[1]))
    return out


def build_tracks(events: pd.DataFrame, layout: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Build deterministic view-space tracks per resource (picker and putaway workers)."""
    view_y = build_view_y_mapper(layout)
    cross_ys = [float(c["y"]) for c in layout.get("cross_aisles", [])]
    dock = layout.get("dock", {"x": 0.0, "y": 0.0})
    dock_xy = (float(dock["x"]), float(dock["y"]))
    bin_xy = {b["bin_id"]: (float(b["x"]), float(b["y"])) for b in layout.get("bins", [])}

    wo_events = events[events["wo_id"].notna()].sort_values("seq")
    if wo_events.empty:
        return {}

    t_global_min = float(events["t_s"].min())
    t_global_max = float(events["t_s"].max())

    tracks: dict[str, dict[str, Any]] = {}
    for actor_id in sorted(wo_events["actor_id"].dropna().unique()):
        actor_rows = wo_events[wo_events["actor_id"] == actor_id]
        actor_kind = str(actor_rows["actor_kind"].iloc[0])

        keyframes: list[dict[str, Any]] = [
            {
                "t": round(t_global_min, 3),
                "x": round(dock_xy[0], 3),
                "y": round(view_y(dock_xy[1]), 3),
                "derived": False,
                "wo_id": None,
            }
        ]
        wo_distances: dict[str, float] = {}

        for wo_id, grp in actor_rows.groupby("wo_id", sort=False):
            starts = grp[grp["type"] == "WO_STARTED"]
            finishes = grp[grp["type"] == "WO_FINISHED"]
            if starts.empty or finishes.empty:
                continue

            start_row = starts.iloc[0]
            finish_row = finishes.iloc[-1]
            t0 = float(start_row["t_s"])
            t_end = float(finish_row["t_s"])
            raw_extra = start_row["extra"]
            extra = json.loads(raw_extra) if isinstance(raw_extra, str) and raw_extra else {}
            stops = list(extra.get("stops", []))

            tasks = grp[grp["type"] == "TASK_CONFIRMED"].sort_values("seq")
            task_times = [float(t) for t in tasks["t_s"]]
            task_derived = [bool(d) for d in tasks["derived"]]

            if len(task_times) != len(stops):
                # Fallback linear interpolation if stops/tasks differ.
                n_s = max(len(stops), 1)
                task_times = [
                    t0 + (t_end - t0) * (i + 1) / (n_s + 1) for i in range(len(stops))
                ]
                task_derived = [True] * len(stops)

            # Idle hold at dock before this WO starts.
            last_kf = keyframes[-1]
            if t0 > last_kf["t"] + 1e-6:
                keyframes.append(
                    {
                        "t": round(t0, 3),
                        "x": round(dock_xy[0], 3),
                        "y": round(view_y(dock_xy[1]), 3),
                        "derived": False,
                        "wo_id": None,
                    }
                )

            cur_xy = dock_xy
            cur_t = t0
            sim_dist = 0.0

            for idx, (stop_bin, stop_t, is_der) in enumerate(
                zip(stops, task_times, task_derived)
            ):
                target_xy = bin_xy[stop_bin]
                leg_pts = expand_leg(cur_xy[0], cur_xy[1], target_xy[0], target_xy[1], cross_ys)
                sim_dist += polyline_length(leg_pts)
                timed_pts = _leg_waypoints_with_times(leg_pts, cur_t, stop_t)
                for pt_idx, (pt_t, pt_x, pt_y) in enumerate(timed_pts):
                    if idx == 0 and pt_idx == 0:
                        keyframes.append(
                            {
                                "t": round(pt_t, 3),
                                "x": round(pt_x, 3),
                                "y": round(view_y(pt_y), 3),
                                "derived": False,
                                "wo_id": str(wo_id),
                            }
                        )
                    elif pt_idx > 0:
                        keyframes.append(
                            {
                                "t": round(pt_t, 3),
                                "x": round(pt_x, 3),
                                "y": round(view_y(pt_y), 3),
                                "derived": is_der,
                                "wo_id": str(wo_id),
                            }
                        )
                cur_xy = target_xy
                cur_t = stop_t

            # Return leg back to dock.
            back_pts = expand_leg(cur_xy[0], cur_xy[1], dock_xy[0], dock_xy[1], cross_ys)
            sim_dist += polyline_length(back_pts)
            timed_back = _leg_waypoints_with_times(back_pts, cur_t, t_end)
            for pt_idx, (pt_t, pt_x, pt_y) in enumerate(timed_back):
                if pt_idx == 0 and stops:
                    continue
                is_end = pt_idx == len(timed_back) - 1
                keyframes.append(
                    {
                        "t": round(pt_t, 3),
                        "x": round(pt_x, 3),
                        "y": round(view_y(pt_y), 3),
                        "derived": (not is_end) and bool(stops),
                        "wo_id": str(wo_id),
                    }
                )

            wo_distances[str(wo_id)] = round(sim_dist, 4)

        if keyframes[-1]["t"] < t_global_max - 1e-6:
            keyframes.append(
                {
                    "t": round(t_global_max, 3),
                    "x": round(dock_xy[0], 3),
                    "y": round(view_y(dock_xy[1]), 3),
                    "derived": False,
                    "wo_id": None,
                }
            )

        tracks[str(actor_id)] = {
            "actor_id": str(actor_id),
            "actor_kind": actor_kind,
            "keyframes": keyframes,
            "wo_distances_m": wo_distances,
        }

    return tracks
