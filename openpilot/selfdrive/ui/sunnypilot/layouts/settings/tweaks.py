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
from openpilot.starpilot.sign_reader.max_speed import KEY as SIGN_MAX_KEY, MAX_OFFSET_KPH, MIN_OFFSET_KPH, OFFSET_KEY
from openpilot.starpilot.sign_reader.memory import saved_limits
from openpilot.starpilot.sign_reader.runtime import KEY as SPEED_SIGNS_KEY
from openpilot.starpilot.spot_monitor.preferences import TRACKER_KEY, read_preferences
from openpilot.starpilot.spot_monitor.recording import KEY as VASM_RECORDING, PROGRESS_KEY as VASM_EXPORT_PROGRESS
from openpilot.starpilot.ui.feature_settings_state import FeatureSettingsRequest
from openpilot.starpilot.spot_monitor.display import (confidence_shown, debug_shown, feeds_shown, indicators_shown,
                                                       set_confidence_shown, set_debug_shown, set_feeds_shown,
                                                       set_indicators_shown)
from openpilot.starpilot.ui.vasm_owner import ENABLED as VASM_ENABLED, VASMOwner
from openpilot.system.ui.lib.application import gui_app
from openpilot.system.ui.lib.multilang import tr
from openpilot.system.ui.sunnypilot.widgets.list_view import button_item_sp, option_item_sp, simple_button_item_sp, toggle_item_sp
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
                            "to be configured in saved V-ASM settings. Can only be changed while parked."),
      initial_state=False,
      callback=self._on_vasm_toggled,
      enabled=lambda: self._vasm_row is not None and self._vasm_row.available,
    )
    self._vasm_export_progress = ""
    self._vasm_record = toggle_item_sp(
      title=self._vasm_record_title,
      description=lambda: tr("Record all three cameras to build and test V-ASM, including the driver camera, which shows you and your " +
                            "passengers. Works parked or driving, with or without sunnypilot engaged; if a drive is already being " +
                            "recorded, the driver camera joins within a minute. Stops when you turn it off, when the drive ends, or " +
                            "after an hour parked. Small shareable copies are then made while parked, one per five minutes."),
      initial_state=False,
      callback=lambda enabled: ui_state.params.put_bool(VASM_RECORDING, enabled),
    )
    self._vasm_tracker = toggle_item_sp(
      title=lambda: tr("Track Cars Around You (Test)"),
      description=lambda: tr("Replace the V-ASM models with a tracker that follows each car from the front wide camera to the cabin " +
                            "camera and back, also while neither camera sees it. A bar at the screen's edge moves down as a car in the next " +
                            "lane comes alongside, and turns red in the blind spot. V-ASM warnings must be on. Display only and still " +
                            "being tested: keep checking your mirrors. Can only be changed while parked."),
      param=TRACKER_KEY,
      enabled=ui_state.is_offroad,
      child=True,
    )
    self._speed_signs = toggle_item_sp(
      title=lambda: tr("Read Speed Signs (Test)"),
      description=lambda: tr("Read speed limit signs with the front wide camera and show the last one beside the set speed. This is " +
                            "still being tested: it can miss a sign, or show one meant for another road. Limits are " +
                            "saved on this device with their place, and shown paler when you drive there again."),
      param=SPEED_SIGNS_KEY,
    )
    self._sign_max_speed = toggle_item_sp(
      title=lambda: tr("Use Speed Signs as Max Speed (Test)"),
      description=lambda: tr("Apply the selected offset to the last speed limit sign while openpilot controls your speed. Your own set speed stays the " +
                            "upper limit, so set it higher than the limits you expect. Raise it with the cruise button to ignore the current sign " +
                            "until the next one. Saved limits count too, and can be mixed up with a road right beside yours. It can misread or miss a " +
                            "sign: watch your speed. Requires Read Speed Signs, and openpilot longitudinal control or cruise button control."),
      param=SIGN_MAX_KEY,
      enabled=self._sign_max_available,
      child=True,
    )
    self._sign_offset = option_item_sp(
      title=lambda: tr("Speed Sign Offset"),
      param=OFFSET_KEY,
      description=lambda: tr("Add this amount to a detected or remembered limit. Choose 0 for the posted speed."),
      min_value=MIN_OFFSET_KPH, max_value=MAX_OFFSET_KPH,
      label_callback=lambda value: f"{value:+d} km/h" if value else "0 km/h",
      enabled=lambda: self._sign_max_available() and self._sign_max_speed.action_item.get_state(),
      inline=True,
    )
    self._speed_bumps = toggle_item_sp(
      title=lambda: tr("Learn and Slow for Speed Bumps"),
      description=lambda: tr("Learn a bump when you brake, cross it, and press the accelerator. Show a warning on later approaches "
                             "in the same direction. With openpilot longitudinal control, slow toward your learned crossing speed. Needs GPS."),
      param="SpeedBumpAssist",
    )
    self._speed_bump_logs = toggle_item_sp(
      title=lambda: tr("Record Speed Bump Logs"),
      description=lambda: tr("Save motion, pedal, speed, and GPS data when you brake while moving. Download the logs from "
                             "speed_bump_events in the V-ASM portal. Recording also works with bump assist off."),
      param="SpeedBumpLogRecording",
      child=True,
    )
    self._forget_limits_button = button_item_sp(
      title=lambda: tr("Saved Speed Limits"), button_text=lambda: tr("FORGET"),
      description=lambda: tr("Delete every speed limit saved from the signs, for example when a wrong one keeps coming back. " +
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
    self._vasm_setup_button = button_item_sp(
      title=lambda: tr("Vision-ASM"), button_text=lambda: tr("SETUP"),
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
      self._vasm_record,
      self._vasm_toggle,
      self._vasm_tracker,
      self._vasm_show_edge_bars,
      self._vasm_show_confidence,
      self._vasm_show_debug,
      self._vasm_show_feeds,
      self._speed_signs,
      self._sign_max_speed,
      self._sign_offset,
      self._forget_limits_button,
      self._speed_bumps,
      self._speed_bump_logs,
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
    saved = read_preferences(ui_state.params)
    self._vasm_owner.apply(FeatureSettingsRequest(key=VASM_ENABLED, expected=saved.raw,
                                                  value="On" if enabled else "Off", confirmation=True))
    self._vasm_refresh_s = 0.0

  def _refresh_vasm(self) -> None:
    now = time.monotonic()
    if now - self._vasm_refresh_s < 1.0:
      return
    self._vasm_refresh_s = now
    self._vasm_row = next((row for row in self._vasm_owner.snapshot().rows if row.key == VASM_ENABLED), None)
    self._vasm_toggle.action_item.set_state(self._vasm_row is not None and self._vasm_row.value == "On")
    self._vasm_export_progress = ui_state.params.get(VASM_EXPORT_PROGRESS) or ""
    self._vasm_record.action_item.set_state(ui_state.params.get_bool(VASM_RECORDING))
    self._vasm_show_edge_bars.action_item.set_state(indicators_shown(ui_state.params))
    self._vasm_show_confidence.action_item.set_state(confidence_shown(ui_state.params))
    self._vasm_show_debug.action_item.set_state(debug_shown(ui_state.params))
    self._vasm_show_feeds.action_item.set_state(feeds_shown(ui_state.params))

  def _vasm_record_title(self) -> str:
    title = tr("Record for V-ASM")
    return f"{title} ({tr('copying')} {self._vasm_export_progress} min)" if self._vasm_export_progress else title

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
