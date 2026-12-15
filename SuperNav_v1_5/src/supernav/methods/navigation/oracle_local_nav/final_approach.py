from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
from scipy import ndimage

from .utils import _movement_frame_paths
from .visual_point import _normalized_point, _unproject_pixel

THRESHOLD = 0.50
_PATCH_RADIUS_PX = 16


def _surface(meta, point, floor_y):
    depth = meta.get("depth")
    if not isinstance(depth, np.ndarray) or depth.ndim != 2 or not depth.size:
        return None
    h, w = depth.shape
    x, y = _normalized_point(point, width=w, height=h)
    u, v = round(x), round(y)
    # 在原始深度图边缘对称缩小窗口，保证点击位置始终是连通区域的种子。
    cx = min(_PATCH_RADIUS_PX, u, w - 1 - u)
    cy = min(_PATCH_RADIUS_PX, v, h - 1 - v)
    if cx < 1 or cy < 1:
        return None
    x0, y0 = u - cx, v - cy
    patch = depth[y0 : v + cy + 1, x0 : u + cx + 1]
    seed = patch[cy - 1 : cy + 2, cx - 1 : cx + 2]
    valid = seed[np.isfinite(seed) & (seed > 0)]
    if valid.size < 5:
        return None
    z = float(np.median(valid))
    mask = np.isfinite(patch) & (patch > 0) & (np.abs(patch - z) <= min(0.35, max(0.08, z * 0.08)))
    components, _ = ndimage.label(mask)
    label = components[cy, cx]
    if not label:
        return None
    rows, cols = np.nonzero(ndimage.binary_erosion(components == label))
    if len(rows) < 4:
        return None
    indices = np.linspace(0, len(rows) - 1, min(512, len(rows)), dtype=int)
    camera = dict(meta, width=w, height=h)
    cloud = np.array(
        [
            _unproject_pixel(camera, x0 + c, y0 + r, float(patch[r, c]))
            for r, c in zip(rows[indices], cols[indices])
        ]
    )
    cloud = cloud[np.isfinite(cloud).all(axis=1) & (cloud[:, 1] > floor_y + 0.05)]
    if len(cloud) < 4:
        return None
    return np.unique(cloud[:, [0, 2]].astype(np.float64), axis=0)


def _distance(points, position):
    return float(np.linalg.norm(points - np.asarray(position)[[0, 2]], axis=1).min())


def _path_length(pathfinder, start, goal):
    path = pathfinder.shortest_path(start, goal)
    return float(path.geodesic_distance) if path is not None else math.inf


def _goal(pathfinder, start, points):
    # 仅从观察侧靠近，避免为了几厘米的差距绕到家具背后。
    origin = start[[0, 2]]
    initial = _distance(points, start)
    best = None
    seen = set()
    for point in points[:: max(1, len(points) // 40)]:
        toward = origin - point
        toward /= np.linalg.norm(toward)
        side = np.array([-toward[1], toward[0]])
        for lateral in (0.0, -0.12, 0.12):
            xy = point + toward * 0.15 + side * lateral
            goal = np.asarray(
                pathfinder.snap_point(np.array([xy[0], start[1], xy[1]], dtype=np.float32))
            )
            if not np.isfinite(goal).all() or abs(goal[1] - start[1]) > 0.35:
                continue
            key = tuple(np.round(goal, 2))
            if key in seen or (goal[[0, 2]] - point) @ toward < -0.01:
                continue
            seen.add(key)
            gap = _distance(points, goal)
            if gap >= initial - 0.01:
                continue
            travel = _path_length(pathfinder, start, goal)
            if not math.isfinite(travel) or travel > min(10.0, initial + 1.0):
                continue
            rank = (gap > THRESHOLD, max(0.0, gap - 0.15), travel)
            if best is None or rank < best[0]:
                best = rank, goal, gap
    return best


def final_approach(
    adapter: Any, session_id: str | None, payload: Mapping[str, Any]
) -> dict[str, Any]:
    session = adapter.navigation_session(session_id)
    ref = payload.get("image_ref")
    meta = session.last_visual_image_refs.get(ref) if isinstance(ref, str) else None
    if not meta or meta.get("capture_seq") != session.latest_visual_capture_seq:
        return {"ok": False, "status": "select_latest_view"}
    point = payload.get("point")
    if (
        not isinstance(point, (list, tuple))
        or len(point) != 2
        or not all(type(x) in (int, float) and 0 <= x <= 1 for x in point)
    ):
        return {"ok": False, "status": "expected_normalized_xy", "steps_executed": 0}
    start = np.asarray(adapter.agent_position(session), dtype=np.float32)
    points = _surface(meta, point, start[1])
    if points is None:
        return {"ok": False, "status": "select_clear_surface", "steps_executed": 0}

    initial = _distance(points, start)
    path_before = session.cumulative_path_length
    nav = {}
    status = "reached"
    if initial > THRESHOLD:
        selected = _goal(adapter.navigation_pathfinder(session), start, points)
        status = "no_reachable_approach"
        if selected is not None:
            _, goal, gap = selected
            nav = adapter.navigate_step(
                session_id,
                {
                    "goal": goal.tolist(),
                    "max_steps": 64,
                    "goal_radius": 0.13,
                    "include_metrics": True,
                    "include_visuals": True,
                    "include_publish_hints": True,
                    "output_dir": payload["output_dir"],
                    "_surface_reached": lambda pos: _distance(points, pos) <= THRESHOLD,
                },
            )
            status = (
                "closest_reachable"
                if nav["nav_status"] == "reached" and gap > THRESHOLD
                else "blocked"
            )
    final = _distance(points, adapter.agent_position(session))
    if final <= THRESHOLD:
        status = "reached"
    result = {
        k: nav[k]
        for k in ("metrics", "step_count", "trace_frame_paths", "visuals", "collided")
        if k in nav
    }
    return dict(
        result,
        ok=True,
        status=status,
        movement_frames=_movement_frame_paths(nav),
        steps_executed=nav.get("steps_executed", 0),
        path_length_m=session.cumulative_path_length - path_before,
        initial_distance_m=initial,
        final_distance_m=final,
        threshold_m=THRESHOLD,
        within_threshold=final <= THRESHOLD,
        surface_samples=len(points),
        view=meta["direction"],
        point=point,
    )
