"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

The Tweaks menu for the comma 4 UI: the same settings as the comma 3X Tweaks panel
(selfdrive/ui/sunnypilot/layouts/settings/tweaks.py), as comma 4 cards.
"""
from collections.abc import Callable

import raylib_nb as rl

from openpilot.selfdrive.ui.mici.layouts.settings.initial_cruise_speed import (
  CENTER_FONT_SIZE, CENTER_LETTER_SPACING, ITEM_DRAG_DISTANCE, SIDE_FONT_SIZE, SIDE_LETTER_SPACING, SpeedScroller,
)
from openpilot.selfdrive.ui.mici.widgets.button import BigButton, BigParamControl, LABEL_COLOR
from openpilot.selfdrive.ui.mici.widgets.dialog import BigDialogBase
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import FONT_SCALE, FontWeight, TextAlignment, gui_app
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets import Widget
from openpilot.system.ui.widgets.label import UnifiedLabel
from openpilot.system.ui.widgets.scroller import NavScroller


class ParamValueScroller(SpeedScroller):
  """The initial max speed scroller, picking one of an int param's values"""
  def __init__(self, param: str, values: list[int], fmt: Callable[[int], str], change_callback: Callable[[], None]):
    super().__init__(change_callback)
    self._param = param
    self._values = values
    self._fmt = fmt

  def show_event(self):
    Widget.show_event(self)
    current = ui_state.params.get(self._param, return_default=True)
    self._options = [self._fmt(v) for v in self._values]  # type: ignore[assignment]  # ty: ignore[invalid-assignment]  # drawn with str()
    self._locked_idx = min(range(len(self._values)), key=lambda i: abs(self._values[i] - current))
    self._center_widths = [measure_text_cached(self._center_font, option, CENTER_FONT_SIZE,
                                               CENTER_LETTER_SPACING * CENTER_FONT_SIZE * FONT_SCALE).x for option in self._options]
    self._side_widths = [measure_text_cached(self._side_font, option, SIDE_FONT_SIZE,
                                             SIDE_LETTER_SPACING * SIDE_FONT_SIZE * FONT_SCALE).x for option in self._options]
    self._scroll_panel.set_offset(-self._locked_idx * ITEM_DRAG_DISTANCE)

  def _lock(self, idx: int):
    self._locked_idx = self._clamp_index(idx)
    ui_state.params.put(self._param, self._values[self._locked_idx])
    self._change_callback()


class ParamValuePicker(BigDialogBase):
  def __init__(self, scroller: ParamValueScroller, unit: str):
    super().__init__()
    self._unit_label = self._child(UnifiedLabel(unit, 36, FontWeight.BOLD, LABEL_COLOR, alignment=TextAlignment.CENTER, letter_spacing=-0.03))
    self._scroller = self._child(scroller)
    self._scroller.set_enabled(lambda: self.enabled and not self.is_dismissing)

  def _render(self, _):
    self._scroller.render(self._rect)
    self._unit_label.render(rl.Rectangle(self._rect.x, self._rect.y + 166, self._rect.width, self._rect.height - 166))


class ParamValueButton(BigButton):
  """A card showing an int param's value. A tap opens a swipe picker"""
  def __init__(self, text: str, param: str, values: list[int], fmt: Callable[[int], str], unit: str, *,
               card_fmt: Callable[[int], str] | None = None, description: str = "", icon: rl.Texture | None = None):
    super().__init__(text, " ", icon=icon, description=description)
    self._param = param
    self._card_fmt = card_fmt or (lambda v: f"{fmt(v)} {unit}")
    self._picker = ParamValuePicker(ParamValueScroller(param, values, fmt, self.refresh), unit)
    self.set_click_callback(lambda: gui_app.push_widget(self._picker))
    self.refresh()

  def _get_label_font_size(self):
    return 42

  def refresh(self):
    self.set_value(self._card_fmt(ui_state.params.get(self._param, return_default=True)))


def _hundredths(v: int) -> str:
  return f"{v / 100:.2f}"


class TweaksLayoutMici(NavScroller):
  def __init__(self):
    super().__init__()
    follow_icon = gui_app.texture("icons_mici/longitudinal/distance_2.png", 64, 64)
    car_icon = gui_app.texture("icons_mici/longitudinal/car.png", 64, 64)

    # dynamic follow
    self._dynamic_follow = BigParamControl("dynamic follow", "DynamicFollow",
                                           description="Vary the follow distance with speed instead of the fixed personality gap.\n" +
                                                       "Requires sunnypilot longitudinal control.")
    follow_min = ParamValueButton("follow time at 0 km/h", "DynamicFollowMinTime", list(range(30, 151, 5)), _hundredths, "sec",
                                  description="Follow time at a standstill and low speed. Shorter is closer.", icon=follow_icon)
    follow_max = ParamValueButton("follow time at 130 km/h", "DynamicFollowMaxTime", list(range(50, 251, 5)), _hundredths, "sec",
                                  description="Follow time at highway speed. Longer is a larger gap.", icon=follow_icon)
    follow_curve = ParamValueButton("follow curve", "DynamicFollowCurve", list(range(50, 301, 5)), _hundredths, "curve", card_fmt=_hundredths,
                                    description="1.00 is a straight line between the two follow times.\n" +
                                                "Below 1.00 opens the gap earlier; above stays tighter until highway speed.",
                                    icon=follow_icon)
    for btn in (follow_min, follow_max, follow_curve):
      btn.set_enabled(lambda: self._dynamic_follow._checked)

    # launch and halt assists
    self._launch_assist = BigParamControl("lead launch assist", "LaunchAssist",
                                          description="When stopped behind a lead that pulls away, launch sooner.\n" +
                                                      "The planner still keeps the safe gap and never overrides brake or gas.")
    launch_eagerness = ParamValueButton("launch eagerness", "LaunchEagerness", list(range(1, 11)), str, "level", card_fmt=lambda v: f"level {v}",
                                        description="How quickly to launch once a stopped lead pulls away.", icon=car_icon)
    launch_eagerness.set_enabled(lambda: self._launch_assist._checked)

    self._halt_assist = BigParamControl("lead halt assist", "ParkAssist",
                                        description="When stopped behind a stopped lead, settle at a closer gap.\n" +
                                                    "The gap returns to normal once the lead moves.")
    standstill_gap = ParamValueButton("standstill gap", "ParkDistance", list(range(100, 301, 10)), _hundredths, "meters",
                                      description="How close to stop behind a stopped lead.", icon=car_icon)
    standstill_gap.set_enabled(lambda: self._halt_assist._checked)

    # lead tracking
    self._radar_only_lead = BigParamControl("radar-only lead tracking", "RadarOnlyLead",
                                            description="Predict the lead's motion from radar alone, as before 1.0,\n" +
                                                        "instead of blending in the driving model's prediction.")

    # toyota reverse cruise
    self._reverse_cruise = BigParamControl("reverse cruise increase", "ToyotaReverseCruise", toggle_callback=self._on_reverse_cruise,
                                           description="A short cruise button press changes the set speed by 5 instead of 1.\n" +
                                                       "Toyota/Lexus with sunnypilot longitudinal control.")
    self._reverse_cruise.set_enabled(lambda: not ui_state.engaged)

    # auto door lock
    self._auto_lock = BigParamControl("auto door lock", "AutoDoorLock",
                                      description="After the car is off and the driver leaves, the driver camera checks the cabin is empty, " +
                                                  "then the doors lock. Toyota/Lexus only.")
    self._auto_windows = BigParamControl("auto close windows", "AutoDoorLockCloseWindows", description="Also close all windows before locking.")
    self._auto_mirrors = BigParamControl("auto fold mirrors", "AutoDoorLockFoldMirrors", description="Also fold the side mirrors before locking.")
    for btn in (self._auto_windows, self._auto_mirrors):
      btn.set_enabled(lambda: self._auto_lock._checked)

    # driving screen
    self._show_gps_info = BigParamControl("show gps readings", "ShowGpsInfo",
                                          description="Show position, speed, heading, altitude and accuracy\n" +
                                                      "from the GPS receiver on the driving screen.")

    self._toggles = (self._dynamic_follow, self._launch_assist, self._halt_assist, self._radar_only_lead, self._reverse_cruise,
                     self._auto_lock, self._auto_windows, self._auto_mirrors, self._show_gps_info)
    self._value_buttons = (follow_min, follow_max, follow_curve, launch_eagerness, standstill_gap)

    self._scroller.add_widgets([
      self._dynamic_follow, follow_min, follow_max, follow_curve,
      self._launch_assist, launch_eagerness,
      self._halt_assist, standstill_gap,
      self._radar_only_lead,
      self._reverse_cruise,
      self._auto_lock, self._auto_windows, self._auto_mirrors,
      self._show_gps_info,
    ])

  def show_event(self):
    super().show_event()
    # pick up changes made elsewhere, like the comma 3X Tweaks panel or sunnylink
    for toggle in self._toggles:
      toggle.refresh()
    for btn in self._value_buttons:
      btn.refresh()

  @staticmethod
  def _on_reverse_cruise(state: bool):
    # captured when the car interface starts: write it now and cycle onroad to apply it
    ui_state.params.put_bool("ToyotaReverseCruise", state, block=True)
    ui_state.params.put_bool("OnroadCycleRequested", True)
