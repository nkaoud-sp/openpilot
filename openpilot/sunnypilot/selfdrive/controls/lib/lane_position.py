"""Estimate the vehicle's lane position from modelV2 road edges."""
from __future__ import annotations

import numpy as np

LANE_POSITION_MAX_LANES = 6
ROAD_EDGE_STD_HIGH = 1.0
ROAD_EDGE_STD_LOW = 2.5
STANDARD_LANE_WIDTH = 3.7
EDGE_RESIDUAL_TIGHT = 0.6
NEAR_FIELD_X_LO = 5.0
NEAR_FIELD_X_HI = 30.0
EDGE_HYSTERESIS = 0.25


def _median_abs_y_near(line, x_lo: float = NEAR_FIELD_X_LO, x_hi: float = NEAR_FIELD_X_HI):
  xs = np.asarray(line.x)
  ys = np.asarray(line.y)
  if xs.size == 0 or ys.size == 0:
    return None
  ys_window = ys[(xs >= x_lo) & (xs <= x_hi)]
  return float(np.median(np.abs(ys_window if ys_window.size else ys)))


def _hysteresis_round(value: float, last: int) -> int:
  if last <= 0:
    return int(round(value))
  if value >= last + 0.5 + EDGE_HYSTERESIS or value <= last - 0.5 - EDGE_HYSTERESIS:
    return int(round(value))
  return last


class LanePositionEstimator:
  """Return (current lane, total lanes, confidence) from road-edge geometry."""

  def __init__(self):
    self._last_total = 0
    self._last_current = 0

  def update(self, modelV2, max_lanes: int = LANE_POSITION_MAX_LANES):
    road_edges = list(modelV2.roadEdges)
    road_edge_stds = list(modelV2.roadEdgeStds)
    if len(road_edges) < 2 or len(road_edge_stds) < 2:
      return 0, 0, "unknown"

    dist_left = _median_abs_y_near(road_edges[0])
    dist_right = _median_abs_y_near(road_edges[1])
    if dist_left is None or dist_right is None:
      return 0, 0, "unknown"

    total_width = dist_left + dist_right
    if total_width < 1.5:
      self._last_total = self._last_current = 0
      return 0, 0, "low"

    total_lanes = min(max(_hysteresis_round(total_width / STANDARD_LANE_WIDTH, self._last_total), 1), max_lanes)
    current_lane = _hysteresis_round(dist_left / STANDARD_LANE_WIDTH + 0.5, self._last_current)
    current_lane = max(min(current_lane, total_lanes), 1)
    self._last_total = total_lanes
    self._last_current = current_lane

    worst_std = max(road_edge_stds[0], road_edge_stds[1])
    residual = abs(total_width - total_lanes * STANDARD_LANE_WIDTH)
    if worst_std < ROAD_EDGE_STD_HIGH and residual < EDGE_RESIDUAL_TIGHT:
      confidence = "high"
    elif worst_std < ROAD_EDGE_STD_LOW or residual < EDGE_RESIDUAL_TIGHT:
      confidence = "medium"
    else:
      confidence = "low"
    return current_lane, total_lanes, confidence
