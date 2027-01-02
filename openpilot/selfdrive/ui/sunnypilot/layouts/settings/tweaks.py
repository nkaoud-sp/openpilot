"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from enum import IntEnum
import time

from openpilot.common.hardware import HARDWARE, COMMA_HARDWARE
from openpilot.selfdrive.ui.sunnypilot.layouts.settings.tweaks_sub_layouts.auto_lock_settings import AutoLockSettingsLayout
from openpilot.selfdrive.ui.sunnypilot.layouts.settings.tweaks_sub_layouts.dynamic_follow_settings import DynamicFollowSettingsLayout
from openpilot.selfdrive.ui.sunnypilot.layouts.settings.tweaks_sub_layouts.launch_assist_settings import LaunchAssistSettingsLayout
from openpilot.selfdrive.ui.sunnypilot.layouts.settings.tweaks_sub_layouts.park_assist_settings import ParkAssistSettingsLayout
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.starpilot.sign_reader.max_speed import KEY as SIGN_MAX_KEY
from openpilot.starpilot.sign_reader.memory import saved_limits
from openpilot.starpilot.sign_reader.runtime import KEY as SPEED_SIGNS_KEY
from openpilot.starpilot.spot_monitor.recording import KEY as RECORDING, PROGRESS_KEY as EXPORT_PROGRESS
from openpilot.starpilot.spot_monitor.display import (confidence_shown, debug_shown, feeds_shown, indicators_shown,
                                                       set_confidence_shown, set_debug_shown, set_feeds_shown,
                                                       set_indicators_shown)
from openpilot.starpilot.spot_monitor.tracker_settings import (HIDE_CARS_KEY, HIDE_STATUS_KEY, HIDE_TRACKER_CONFIDENCE_KEY, enabled as tracker_enabled,
                                                               set_shown, shown, switch_tracker, switch_vasm)
from openpilot.starpilot.ui.vasm_owner import ENABLED as VASM_ENABLED, VASMOwner
from openpilot.system.ui.lib.application import gui_app
from openpilot.system.ui.lib.multilang import tr
from openpilot.system.ui.sunnypilot.widgets.list_view import button_item_sp, simple_button_item_sp, toggle_item_sp
from openpilot.system.ui.widgets import DialogResult, Widget
from openpilot.system.ui.widgets.confirm_dialog import ConfirmDialog
from openpilot.system.ui.widgets.scroller_tici import Scroller


class PanelType(IntEnum):
  TWEAKS = 0
  DYNAMIC_FOLLOW = 1
  LAUNCH = 2
  PARK = 3
  AUTO_LOCK = 4


class TweaksLayout(Widget):
  def __init__(self):
    super().__init__()

    self._current_panel = PanelType.TWEAKS
    self._vision_asm_setup = None
    self._dynamic_follow_layout = DynamicFollowSettingsLayout(lambda: self._set_current_panel(PanelType.TWEAKS))
    self._launch_layout = LaunchAssistSettingsLayout(lambda: self._set_current_panel(PanelType.TWEAKS))
    self._park_layout = ParkAssistSettingsLayout(lambda: self._set_current_panel(PanelType.TWEAKS))
    self._auto_lock_layout = AutoLockSettingsLayout(lambda: self._set_current_panel(PanelType.TWEAKS))

    self._dynamic_follow = toggle_item_sp(
      title=lambda: tr("Dynamic Follow Distance"),
      description=lambda: tr("Vary the follow distance with vehicle speed instead of using the fixed driving " +
                            "personality gap. Requires openpilot longitudinal control."),
      param="DynamicFollow",
    )
    self._dynamic_follow_button = simple_button_item_sp(
      button_text=lambda: tr("Manage Dynamic Follow Settings"),
      button_width=800,
      callback=lambda: self._set_current_panel(PanelType.DYNAMIC_FOLLOW),
    )
    self._launch_assist = toggle_item_sp(
      title=lambda: tr("Lead Launch Assist"),
      description=lambda: tr("When stopped behind a lead that pulls away, launch sooner instead of waiting for " +
                            "the model. The radar-based planner still enforces the safe gap, and it only acts " +
                            "from a full stop and never overrides the brake or gas. Requires openpilot " +
                            "longitudinal control."),
      param="LaunchAssist",
    )
    self._launch_assist_button = simple_button_item_sp(
      button_text=lambda: tr("Manage Launch Assist Settings"),
      button_width=800,
      callback=lambda: self._set_current_panel(PanelType.LAUNCH),
    )
    self._park_assist = toggle_item_sp(
      title=lambda: tr("Lead Halt Assist"),
      description=lambda: tr("When stopped behind a stopped lead, settle at a closer gap than the default. The " +
                            "gap smoothly returns to normal once the lead moves. Only acts near a standstill. " +
                            "Requires openpilot longitudinal control."),
      param="ParkAssist",
    )
    self._park_assist_button = simple_button_item_sp(
      button_text=lambda: tr("Manage Halt Assist Settings"),
      button_width=800,
      callback=lambda: self._set_current_panel(PanelType.PARK),
    )
    self._radar_only_lead = toggle_item_sp(
      title=lambda: tr("Radar-Only Lead Tracking"),
      description=lambda: tr("Predict how the lead vehicle will move from radar alone, as sunnypilot did before 1.0, instead of " +
                            "blending in the driving model's prediction. Following and stopping behind a lead then feel like " +
                            "older versions. Requires openpilot longitudinal control."),
      param="RadarOnlyLead",
    )
    self._reverse_cruise = toggle_item_sp(
      title=lambda: tr("Reverse Cruise Increase"),
      description=lambda: tr("Make a short cruise-control button press increase the set speed by 5 instead of 1. " +
                            "Toyota/Lexus only. Requires openpilot longitudinal control."),
      param="ToyotaReverseCruise",
      callback=self._on_reverse_cruise,
      enabled=lambda: not ui_state.engaged,
    )
    self._hide_lead_chevron = toggle_item_sp(
      title=lambda: tr("Hide Lead Chevron"),
      description=lambda: tr("Hide the chevron drawn under the lead vehicle on the driving screen. " +
                            "Metrics below the chevron (Visuals > Display Metrics Below Chevron) are not affected."),
      param="HideLeadChevron",
    )
    self._use_c4_ui = toggle_item_sp(
      title=lambda: tr("Use comma 4 Driving UI"),
      description=lambda: tr("Run the comma 4 interface on this device, scaled up to fill the screen. Settings then use the " +
                            "comma 4 layout, which has no Tweaks menu: switch back from its settings with \"use 3X UI\". " +
                            "Takes effect after a reboot."),
      param="UseC4UI",
      callback=self._on_use_c4_ui,
      enabled=lambda: not ui_state.engaged,
    )
    self._vasm_owner = VASMOwner(ui_state.params, lambda: ui_state.is_offroad())
    self._vasm_row = None
    self._vasm_refresh_s = 0.0
    self._vasm_toggle = toggle_item_sp(
      title=lambda: tr("Visual Adjacent-Spot Warnings (V-ASM)"),
      description=lambda: tr("Warn when a vehicle is seen in an adjacent lane by the cabin camera model. Requires camera regions " +
                            "to be configured in saved V-ASM settings. Turning it on turns V-Tracker off: only one of them can run. " +
                            "Can only be changed while parked."),
      initial_state=False,
      callback=self._on_vasm_toggled,
      enabled=lambda: self._vasm_row is not None and self._vasm_row.available,
    )
    self._tracker_toggle = toggle_item_sp(
      title=lambda: tr("V-Tracker: Cars Around You (Test)"),
      description=lambda: tr("Follow each car from the front wide camera to the cabin camera and back, also while neither camera sees it. Cars in " +
                            "the next lanes move along the screen's edges, and turn red in your blind spot. Needs no setup. " +
                            "Turning it on turns V-ASM off: only one of them can run. Display only and still being tested: keep " +
                            "checking your mirrors. Can only be changed while parked."),
      initial_state=False,
      callback=self._on_tracker_toggled,
      enabled=ui_state.is_offroad,
    )
    self._tracker_show_cars = self._display_toggle(
      lambda: tr("Show V-Tracker Cars"), lambda: tr("Show the cars it follows at the screen's edges, red in your blind spot."), HIDE_CARS_KEY)
    self._tracker_show_confidence = self._display_toggle(
      lambda: tr("Show V-Tracker Confidence"), lambda: tr("Show how sure it is of a car in your blind spot, left and right, from 0 to 1."),
      HIDE_TRACKER_CONFIDENCE_KEY)
    self._tracker_show_status = self._display_toggle(
      lambda: tr("Show V-Tracker Status"), lambda: tr("Show two lines on the driving screen: whether it runs, how busy it is, and how many cars it follows."),
      HIDE_STATUS_KEY)
    self._export_progress = ""
    self._record = toggle_item_sp(
      title=self._record_title,
      description=lambda: tr("Record all three cameras to build and test V-Tracker, including the driver camera, which shows you and your " +
                            "passengers. Works parked or driving, with or without sunnypilot engaged, and with V-Tracker off; if a drive is already being " +
                            "recorded, the driver camera joins within a minute. Stops when you turn it off, when the drive ends, or " +
                            "after an hour parked. Small shareable copies are then made while parked, one per five minutes."),
      initial_state=False,
      callback=lambda enabled: ui_state.params.put_bool(RECORDING, enabled),
    )
    self._speed_signs = toggle_item_sp(
      title=lambda: tr("Read Speed Signs (Test)"),
      description=lambda: tr("Read speed limit signs with the front wide camera and show the last one beside the set speed. This is " +
                            "still being tested: it can miss a sign, or show one meant for another road. Limits are " +
                            "saved on this device with their place, and shown paler when you drive there again. Tap the sign on the driving " +
                            "screen to ignore it from now on: it turns grey, and another tap uses it again. Hold it for two seconds to delete " +
                            "what is saved of it."),
      param=SPEED_SIGNS_KEY,
    )
    self._sign_max_speed = toggle_item_sp(
      title=lambda: tr("Use Speed Signs as Max Speed (Test)"),
      description=lambda: tr("Drive at most 5 km/h over the last speed limit sign while openpilot controls your speed. Your own set speed stays the " +
                            "upper limit, so set it higher than the limits you expect. Raise it with the cruise button to ignore the current sign " +
                            "until the next one, or go faster with the accelerator to keep that speed until then or until you brake. Saved limits " +
                            "count too, and can be mixed up with a road right beside yours. It can misread or miss a " +
                            "sign: watch your speed. Requires Read Speed Signs, and openpilot longitudinal control or cruise button control."),
      param=SIGN_MAX_KEY,
      enabled=self._sign_max_available,
      child=True,
    )
    self._forget_limits_button = button_item_sp(
      title=lambda: tr("Saved Speed Limits"), button_text=lambda: tr("FORGET"),
      description=lambda: tr("Delete every speed limit saved from the signs, also the ignored ones. " +
                            "Can only be done while parked."),
      callback=self._on_forget_limits, enabled=ui_state.is_offroad,
    )
    self._vasm_show_edge_bars = toggle_item_sp(
      title=lambda: tr("Show V-ASM Edge Bars"),
      description=lambda: tr("Show the red edge bars for narrow road, front wide, and cabin camera detections. Warnings are unaffected."),
      initial_state=True,
      callback=lambda enabled: set_indicators_shown(ui_state.params, enabled),
      child=True,
    )
    self._vasm_show_confidence = toggle_item_sp(
      title=lambda: tr("Show V-ASM Confidence"),
      description=lambda: tr("Show the V-ASM confidence readouts. Warnings are unaffected."),
      initial_state=True,
      callback=lambda enabled: set_confidence_shown(ui_state.params, enabled),
      child=True,
    )
    self._vasm_show_debug = toggle_item_sp(
      title=lambda: tr("Show V-ASM Debug Status"),
      description=lambda: tr("Status lines on the driving screen: setting, process, messages, and runtime per camera."),
      initial_state=True,
      callback=lambda enabled: set_debug_shown(ui_state.params, enabled),
      child=True,
    )
    self._vasm_show_feeds = toggle_item_sp(
      title=lambda: tr("Show V-ASM Detection Feeds"),
      description=lambda: tr("When a window detects a vehicle, show its live camera view in the screen corner until one second after it clears."),
      initial_state=False,
      callback=lambda enabled: set_feeds_shown(ui_state.params, enabled),
      child=True,
    )
    for item in (self._vasm_show_edge_bars, self._vasm_show_confidence, self._vasm_show_debug, self._vasm_show_feeds):
      item.set_visible(lambda: self._vasm_toggle.action_item.get_state())
    for item in (self._tracker_show_cars, self._tracker_show_confidence, self._tracker_show_status):
      item.set_visible(lambda: self._tracker_toggle.action_item.get_state())
    self._vasm_setup_button = button_item_sp(
      title=lambda: tr("V-ASM Camera Regions"), button_text=lambda: tr("SETUP"),
      description=lambda: tr("Use the cabin camera for adjacent-car warnings. Configure visible window regions while parked. " +
                            "Display only; does not change lane-change assistance."),
      callback=self._open_vision_asm, enabled=ui_state.is_offroad,
    )
    self._auto_lock_button = simple_button_item_sp(
      button_text=lambda: tr("Auto Door Lock"),
      button_width=800,
      callback=lambda: self._set_current_panel(PanelType.AUTO_LOCK),
    )
    self._lane_position_indicator = toggle_item_sp(
      title=lambda: tr("Lane Position Indicator"),
      description=lambda: tr("Show the detected lane count and your current lane on the driving screen. "
                            "The border color reflects detection confidence."),
      param="LanePositionIndicator",
    )
    self._show_gps_info = toggle_item_sp(
      title=lambda: tr("Show GPS Readings"),
      description=lambda: tr("Show latitude, longitude, speed, heading, altitude, accuracy, and satellite count " +
                            "from the GPS receiver on the driving screen."),
      param="ShowGpsInfo",
    )

    items = [
      self._dynamic_follow,
      self._dynamic_follow_button,
      self._launch_assist,
      self._launch_assist_button,
      self._park_assist,
      self._park_assist_button,
      self._radar_only_lead,
      self._reverse_cruise,
      self._hide_lead_chevron,
      self._tracker_toggle,
      self._tracker_show_cars,
      self._tracker_show_confidence,
      self._tracker_show_status,
      self._record,
      self._vasm_toggle,
      self._vasm_show_edge_bars,
      self._vasm_show_confidence,
      self._vasm_show_debug,
      self._vasm_show_feeds,
      self._speed_signs,
      self._sign_max_speed,
      self._forget_limits_button,
      self._use_c4_ui,
      self._auto_lock_button,
      self._lane_position_indicator,
      self._show_gps_info,
    ]
    if COMMA_HARDWARE and HARDWARE.get_device_type() == "tizi":
      items.insert(items.index(self._vasm_toggle) + 1, self._vasm_setup_button)
    self._scroller = Scroller(items, line_separator=True, spacing=0)

  def _render(self, rect):
    if self._current_panel == PanelType.DYNAMIC_FOLLOW:
      self._dynamic_follow_layout.render(rect)
    elif self._current_panel == PanelType.LAUNCH:
      self._launch_layout.render(rect)
    elif self._current_panel == PanelType.PARK:
      self._park_layout.render(rect)
    elif self._current_panel == PanelType.AUTO_LOCK:
      self._auto_lock_layout.render(rect)
    else:
      self._scroller.render(rect)

  def show_event(self):
    self._set_current_panel(PanelType.TWEAKS)
    self._scroller.show_event()

  def _set_current_panel(self, panel: PanelType):
    self._current_panel = panel
    if panel == PanelType.DYNAMIC_FOLLOW:
      self._dynamic_follow_layout.show_event()
    elif panel == PanelType.LAUNCH:
      self._launch_layout.show_event()
    elif panel == PanelType.PARK:
      self._park_layout.show_event()
    elif panel == PanelType.AUTO_LOCK:
      self._auto_lock_layout.show_event()

  def _open_vision_asm(self):
    if not ui_state.is_offroad():
      return
    if self._vision_asm_setup is None:
      from openpilot.selfdrive.ui.sunnypilot.layouts.settings.vision_asm import VisionASMSetup
      self._vision_asm_setup = VisionASMSetup()
    gui_app.push_widget(self._vision_asm_setup)

  def _on_vasm_toggled(self, enabled: bool) -> None:
    switch_vasm(ui_state.params, enabled, ui_state.is_offroad)
    self._vasm_refresh_s = 0.0

  def _on_tracker_toggled(self, enabled: bool) -> None:
    switch_tracker(ui_state.params, enabled, ui_state.is_offroad)
    self._vasm_refresh_s = 0.0

  @staticmethod
  def _display_toggle(title, description, hide_key: str):
    return toggle_item_sp(title=title, description=description, initial_state=True, child=True,
                          callback=lambda show: set_shown(ui_state.params, hide_key, show))

  def _refresh_vasm(self) -> None:
    now = time.monotonic()
    if now - self._vasm_refresh_s < 1.0:
      return
    self._vasm_refresh_s = now
    self._vasm_row = next((row for row in self._vasm_owner.snapshot().rows if row.key == VASM_ENABLED), None)
    self._vasm_toggle.action_item.set_state(self._vasm_row is not None and self._vasm_row.value == "On")
    self._tracker_toggle.action_item.set_state(tracker_enabled(ui_state.params))
    self._tracker_show_cars.action_item.set_state(shown(ui_state.params, HIDE_CARS_KEY))
    self._tracker_show_confidence.action_item.set_state(shown(ui_state.params, HIDE_TRACKER_CONFIDENCE_KEY))
    self._tracker_show_status.action_item.set_state(shown(ui_state.params, HIDE_STATUS_KEY))
    self._export_progress = ui_state.params.get(EXPORT_PROGRESS) or ""
    self._record.action_item.set_state(ui_state.params.get_bool(RECORDING))
    self._vasm_show_edge_bars.action_item.set_state(indicators_shown(ui_state.params))
    self._vasm_show_confidence.action_item.set_state(confidence_shown(ui_state.params))
    self._vasm_show_debug.action_item.set_state(debug_shown(ui_state.params))
    self._vasm_show_feeds.action_item.set_state(feeds_shown(ui_state.params))

  def _record_title(self) -> str:
    title = tr("Record for V-Tracker")
    return f"{title} ({tr('copying')} {self._export_progress} min)" if self._export_progress else title

  def _sign_max_available(self) -> bool:
    controls_speed = ui_state.has_longitudinal_control or (ui_state.CP_SP is not None and not ui_state.CP_SP.pcmCruiseSpeed)
    return controls_speed and not ui_state.engaged and self._speed_signs.action_item.get_state()

  @staticmethod
  def _on_forget_limits() -> None:
    def _forget(result):
      if result == DialogResult.CONFIRM and ui_state.is_offroad():
        saved_limits().unlink(missing_ok=True)

    gui_app.push_widget(ConfirmDialog(tr("Delete all saved speed limits?"), tr("Delete"), callback=_forget))

  @staticmethod
  def _on_use_c4_ui(state: bool):
    def _reboot(result):
      if result == DialogResult.CONFIRM and not ui_state.engaged:
        ui_state.params.put_bool("DoReboot", True)

    gui_app.push_widget(ConfirmDialog(tr("Reboot required to switch the interface. Reboot now?"), tr("Reboot"), callback=_reboot))

  @staticmethod
  def _on_reverse_cruise(state: bool):
    # The value is captured when the car interface starts, so cycle onroad to
    # apply it without requiring a full device reboot.
    ui_state.params.put_bool("ToyotaReverseCruise", state)
    ui_state.params.put_bool("OnroadCycleRequested", True)

  def _update_state(self):
    super()._update_state()
    self._refresh_vasm()
    self._dynamic_follow_button.action_item.set_enabled(self._dynamic_follow.action_item.get_state())
    self._launch_assist_button.action_item.set_enabled(self._launch_assist.action_item.get_state())
    self._park_assist_button.action_item.set_enabled(self._park_assist.action_item.get_state())
