"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import raylib_nb as rl

from openpilot.common.constants import CV
from openpilot.selfdrive.navigation.helpers import latest_gps_source
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import gui_app, FontWeight

CARDINALS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
BEARING_UNKNOWN = 180.0  # bearingAccuracyDeg reported without a usable heading

BACKGROUND_COLOR = rl.Color(0, 0, 0, 120)
TEXT_COLOR = rl.Color(255, 255, 255, 230)
NO_FIX_COLOR = rl.Color(255, 255, 255, 140)


def format_gps(gps, is_metric: bool) -> list[str]:
  """Lines describing a gpsLocation/gpsLocationExternal fix."""
  speed = f"{gps.speed * (CV.MS_TO_KPH if is_metric else CV.MS_TO_MPH):.0f} {'km/h' if is_metric else 'mph'}"
  if 0 < gps.bearingAccuracyDeg < BEARING_UNKNOWN:
    bearing = gps.bearingDeg % 360
    speed += f"  {CARDINALS[round(bearing / 45) % 8]} {round(bearing) % 360}°"

  def distance(meters: float, decimals: int = 0) -> str:
    return f"{meters:.{decimals}f} m" if is_metric else f"{meters * CV.METER_TO_FOOT:.0f} ft"

  lines = [f"Lat {gps.latitude:.5f}", f"Lon {gps.longitude:.5f}", speed, f"Alt {distance(gps.altitude)}"]

  # the qcom receiver reports neither of these
  quality = []
  if gps.horizontalAccuracy > 0:
    quality.append(f"Acc {distance(gps.horizontalAccuracy, 1)}")
  if gps.satelliteCount > 0:
    quality.append(f"{gps.satelliteCount} sats")
  if quality:
    lines.append("  ".join(quality))
  return lines


class GpsInfoRenderer:
  """Current GPS readings, in a fixed width box anchored by its top right corner."""

  def __init__(self, font_size: int, width: int, padding: int):
    self._font: rl.Font = gui_app.font(FontWeight.SEMI_BOLD)
    self._font_size = font_size
    self._line_height = round(font_size * 1.2)
    self._width = width
    self._padding = padding

  def render(self, right: float, top: float) -> None:
    source = latest_gps_source(ui_state.sm)
    lines = format_gps(ui_state.sm[source], ui_state.is_metric) if source else ["GPS: no fix"]
    color = TEXT_COLOR if source else NO_FIX_COLOR

    x = right - self._width
    height = len(lines) * self._line_height + 2 * self._padding
    rl.draw_rectangle_rounded(rl.Rectangle(x, top, self._width, height), 0.15, 10, BACKGROUND_COLOR)
    # left aligned on purpose: text measurements are cached forever, and these strings keep changing
    for i, line in enumerate(lines):
      pos = rl.Vector2(x + self._padding, top + self._padding + i * self._line_height)
      rl.draw_text_ex(self._font, line, pos, self._font_size, 0, color)
