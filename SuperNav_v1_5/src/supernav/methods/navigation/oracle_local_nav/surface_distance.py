from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from .visual_point import _normalized_point, _unproject_pixel


def measure_distance(adapter: Any, session_id: str | None, payload: Mapping[str, Any]) -> dict[str, Any]:
    session = adapter.navigation_session(session_id)
    ref = payload.get("image_ref")
    meta = session.last_visual_image_refs.get(ref) if isinstance(ref, str) else None
    if not meta or meta.get("capture_seq") != session.latest_visual_capture_seq:
        return {"ok": False, "status": "select_latest_view"}
    position = adapter.agent_position(session)
    return surface_distance(meta, payload.get("point"), position)


def surface_distance(meta: Mapping[str, Any], point: Any, position: Any) -> dict[str, Any]:
    if not isinstance(point, (list, tuple)) or len(point) != 2 or any(
        type(x) not in (int, float) or not 0 <= x <= 1 for x in point
    ):
        return {"ok": False, "status": "expected_normalized_xy"}
    depth = meta.get("depth")
    if not isinstance(depth, np.ndarray) or depth.ndim != 2 or not depth.size:
        return {"ok": False, "status": "depth_unavailable"}
    height, width = depth.shape
    x, y = _normalized_point(point, width=width, height=height)
    u, v = round(x), round(y)
    center = float(depth[v, u])
    if not math.isfinite(center) or center <= 0:
        return {"ok": False, "status": "invalid_depth_select_another_point"}

    # 边缘处可能混入遮挡物或背景，要求邻域与中心深度一致。
    patch = depth[max(0, v - 1):v + 2, max(0, u - 1):u + 2]
    valid = np.isfinite(patch) & (patch > 0) & (np.abs(patch - center) <= max(0.015, 0.05 * center))
    if np.count_nonzero(valid) < 0.75 * patch.size:
        return {"ok": False, "status": "mixed_depth_select_surface_interior"}

    # 使用原始深度分辨率计算射线，避免缩放后的 RGB 图像改变测距结果。
    surface = _unproject_pixel(dict(meta, width=width, height=height), u, v, center)
    delta = surface.astype(np.float64) - np.asarray(position, dtype=np.float64)
    horizontal = math.hypot(delta[0], delta[2])
    if not math.isfinite(horizontal):
        return {"ok": False, "status": "depth_unavailable"}
    return {
        "ok": True,
        "view": meta["direction"],
        "point": list(point),
        "depth_m": center,
        "horizontal_distance_m": horizontal,
        "threshold_m": 0.50, "within_threshold": horizontal <= 0.50,
    }
