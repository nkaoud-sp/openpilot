"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import time

import raylib_nb as rl

from openpilot.common.constants import CV
from openpilot.selfdrive.ui.mici.onroad.torque_bar import TorqueBar
from openpilot.selfdrive.ui.sunnypilot.onroad.developer_ui import DeveloperUiRenderer, DeveloperUiState, get_bottom_dev_ui_offset
from openpilot.selfdrive.ui.sunnypilot.onroad.gps_info import GpsInfoRenderer
from openpilot.selfdrive.ui.sunnypilot.onroad.road_name import RoadNameRenderer
from openpilot.selfdrive.ui.sunnypilot.onroad.rocket_fuel import RocketFuel
from openpilot.selfdrive.ui.sunnypilot.onroad.speed_limit import SpeedLimitRenderer
from openpilot.selfdrive.ui.sunnypilot.onroad.speed_sign import SpeedSignRenderer
from openpilot.selfdrive.ui.sunnypilot.onroad.smart_cruise_control import SmartCruiseControlRenderer
from openpilot.selfdrive.ui.sunnypilot.onroad.long_assist_indicators import LongAssistIndicatorsRenderer
from openpilot.selfdrive.ui.sunnypilot.onroad.turn_signal import TurnSignalController
from openpilot.selfdrive.ui.sunnypilot.onroad.blind_spot_indicators import BlindSpotIndicators
from openpilot.selfdrive.ui.sunnypilot.onroad.vasm_indicators import VASMIndicators
from openpilot.selfdrive.ui.sunnypilot.onroad.detection_feeds import DetectionFeeds
from openpilot.selfdrive.ui.sunnypilot.onroad.circular_alerts import CircularAlertsRenderer
from openpilot.selfdrive.ui.sunnypilot.onroad.speed_renderer import SpeedRenderer
from openpilot.selfdrive.ui.ui_state import ui_state, UIStatus
from openpilot.selfdrive.ui.onroad.hud_renderer import HudRenderer, UI_CONFIG, FONT_SIZES, COLORS, CRUISE_DISABLED_CHAR
from openpilot.system.ui.lib.application import FontWeight, gui_app
from openpilot.system.ui.lib.multilang import tr
from openpilot.system.ui.lib.text_measure import measure_text_cached

SLA_ACTIVE_COLOR = rl.Color(0x91, 0x9b, 0x95, 0xff)


class HudRendererSP(HudRenderer):
  def __init__(self):
    super().__init__()
    self.developer_ui = DeveloperUiRenderer()
    self.gps_info_renderer = GpsInfoRenderer(font_size=42, width=400, padding=12)
    self.road_name_renderer = RoadNameRenderer()
    self.rocket_fuel = RocketFuel()
    self.speed_limit_renderer = SpeedLimitRenderer()
    self.bump_hit = None
    self.pending_bump = ""
    self.bump_notice_until = 0.0
    self.speed_sign_renderer = SpeedSignRenderer()
    self.smart_cruise_control_renderer = SmartCruiseControlRenderer()
    self.long_assist_indicators_renderer = LongAssistIndicatorsRenderer()
    self.turn_signal_controller = TurnSignalController()
    # Delay texture loading until carState is available. This keeps the UI
    # startup path independent of the optional BSM/V-ASM indicator assets.
    self.blind_spot_indicators: BlindSpotIndicators | None = None
    self.vasm_indicators = VASMIndicators()
    self.detection_feeds = DetectionFeeds()
    self.circular_alerts_renderer = CircularAlertsRenderer()
    self.speed_renderer = SpeedRenderer()
    self._torque_bar = TorqueBar(scale=3.0, always=True)

    self.pcm_cruise_speed: bool = True
    self.show_icbm_status: bool = False
    self.icbm_active_counter: int = 0
    self.speed_cluster: float = 0.0
    self.speed_conv: float = CV.MS_TO_KPH if ui_state.is_metric else CV.MS_TO_MPH

  def _update_state(self) -> None:
    if not ui_state.received_since_started("carState"):
      return

    if self.blind_spot_indicators is None:
      self.blind_spot_indicators = BlindSpotIndicators(car_icon=False)

    if ui_state.CP_SP is not None:
      self.pcm_cruise_speed = ui_state.CP_SP.pcmCruiseSpeed
    self.speed_conv = CV.MS_TO_KPH if ui_state.is_metric else CV.MS_TO_MPH
    self.speed_cluster = ui_state.sm['carState'].cruiseState.speedCluster * self.speed_conv

    super()._update_state()
    self.road_name_renderer.update()
    self.speed_limit_renderer.update()
    self.speed_sign_renderer.update()
    self.smart_cruise_control_renderer.update()
    self.long_assist_indicators_renderer.update()
    self.turn_signal_controller.update()
    self.blind_spot_indicators.update()
    self.vasm_indicators.update(ui_state.vasm)
    self.detection_feeds.update(ui_state.vasm)
    self.circular_alerts_renderer.update()
    self.speed_renderer.update()

  def _get_icbm_status(self):
    if not self.pcm_cruise_speed and ui_state.sm['carControl'].enabled:
      if round(self.set_speed) != round(self.speed_cluster):
        self.icbm_active_counter = 3 * gui_app.target_fps  # 3 seconds usually
      elif self.icbm_active_counter > 0:
        self.icbm_active_counter -= 1
    else:
      self.icbm_active_counter = 0

    self.show_icbm_status = self.icbm_active_counter > 0

  def _draw_set_speed(self, rect: rl.Rectangle) -> None:
    long_plan_sp = ui_state.sm['longitudinalPlanSP']
    long_override = ui_state.sm['carControl'].cruiseControl.override
    self._get_icbm_status()

    set_speed_width = UI_CONFIG.set_speed_width_metric if ui_state.is_metric else UI_CONFIG.set_speed_width_imperial
    x = rect.x + 60 + (UI_CONFIG.set_speed_width_imperial - set_speed_width) // 2
    y = rect.y + 45

    set_speed_rect = rl.Rectangle(x, y, set_speed_width, UI_CONFIG.set_speed_height)
    rl.draw_rectangle_rounded(set_speed_rect, 0.35, 10, COLORS.BLACK_TRANSLUCENT)
    rl.draw_rectangle_rounded_lines_ex(set_speed_rect, 0.35, 10, 6, COLORS.BORDER_TRANSLUCENT)

    max_color = COLORS.GREY
    set_speed_color = COLORS.DARK_GREY
    if self.is_cruise_set:
      set_speed_color = COLORS.WHITE
      if long_plan_sp.speedLimit.assist.active:
        set_speed_color = SLA_ACTIVE_COLOR if long_override else rl.Color(0, 0xff, 0, 0xff)
        max_color = SLA_ACTIVE_COLOR if long_override else rl.Color(0x80, 0xd8, 0xa6, 0xff)
      else:
        if ui_state.status == UIStatus.ENGAGED:
          max_color = COLORS.ENGAGED
        elif ui_state.status == UIStatus.DISENGAGED:
          max_color = COLORS.DISENGAGED
        elif ui_state.status == UIStatus.OVERRIDE:
          max_color = COLORS.OVERRIDE

    max_str_size = 60 if self.show_icbm_status else 40
    max_str_y = 15 if self.show_icbm_status else 27

    max_text = str(round(self.speed_cluster)) if self.show_icbm_status else tr("MAX")
    max_text_width = measure_text_cached(self._font_semi_bold, max_text, max_str_size).x
    rl.draw_text_ex(
      self._font_semi_bold,
      max_text,
      rl.Vector2(x + (set_speed_width - max_text_width) / 2, y + max_str_y),
      max_str_size,
      0,
      max_color,
    )

    set_speed_text = CRUISE_DISABLED_CHAR if not self.is_cruise_set else str(round(self.set_speed))
    speed_text_width = measure_text_cached(self._font_bold, set_speed_text, FONT_SIZES.set_speed).x
    rl.draw_text_ex(
      self._font_bold,
      set_speed_text,
      rl.Vector2(x + (set_speed_width - speed_text_width) / 2, y + 77),
      FONT_SIZES.set_speed,
      0,
      set_speed_color,
    )

  def _draw_current_speed(self, rect: rl.Rectangle) -> None:
    self.speed_renderer.render(rect)

  def dismiss_bump_at(self, pos) -> bool:
    if self.bump_hit is None:
      return False
    x, y, bump_id = self.bump_hit
    if abs(pos.x - x) + abs(pos.y - y) > 60:
      return False
    ui_state.params.put("DismissSpeedBump", bump_id)
    self.pending_bump = bump_id
    self.bump_hit = None
    return True

  def _draw_bump(self, rect):
    self.bump_hit = None
    sm = ui_state.sm
    plan = sm["longitudinalPlanSP"]
    fresh = sm.alive["longitudinalPlanSP"] and sm.valid["longitudinalPlanSP"]
    now = time.monotonic()
    if fresh and self.pending_bump and plan.deletedSpeedBumpId == self.pending_bump:
      self.pending_bump = ""
      self.bump_notice_until = now + 2
    x, y = int(rect.x + rect.width - 130), int(rect.y + 140)
    if now < self.bump_notice_until:
      text, size = "Speed Bump Deleted", 28
      font = gui_app.font(FontWeight.BOLD)
      space = measure_text_cached(font, text, size)
      pill = rl.Rectangle(min(x - space.x / 2 - 16, rect.x + rect.width - space.x - 40), y + 68, space.x + 32, space.y + 16)
      rl.draw_rectangle_rounded(pill, 1.0, 12, rl.Color(180, 24, 24, 255))
      rl.draw_text_ex(font, text, rl.Vector2(pill.x + 16, pill.y + 8), size, 0, rl.WHITE)
    if fresh and plan.speedBumpAhead and plan.speedBumpId and plan.speedBumpId != self.pending_bump:
      self.bump_hit = (x, y, plan.speedBumpId)
      rl.draw_poly(rl.Vector2(x, y), 4, 60, 0, rl.BLACK)
      rl.draw_poly(rl.Vector2(x, y), 4, 55, 0, rl.Color(255, 199, 40, 255))
      rl.draw_ellipse(x, y + 8, 22, 13, rl.BLACK)
      rl.draw_rectangle(x - 34, y + 8, 68, 6, rl.BLACK)
      rl.draw_rectangle(x - 23, y + 14, 46, 9, rl.Color(255, 199, 40, 255))

  def _draw_bump_no_gps(self, rect):
    sm = ui_state.sm
    if not (sm.alive["longitudinalPlanSP"] and sm.valid["longitudinalPlanSP"] and sm["longitudinalPlanSP"].speedBumpNoGps):
      return
    text, size = tr("No GPS: speed bumps unavailable"), 36
    font = gui_app.font(FontWeight.BOLD)
    space = measure_text_cached(font, text, size)
    pill = rl.Rectangle(rect.x + (rect.width - space.x) / 2 - 24, rect.y + 320, space.x + 48, space.y + 20)
    rl.draw_rectangle_rounded(pill, 1.0, 12, rl.Color(0, 0, 0, 190))
    rl.draw_text_ex(font, text, rl.Vector2(pill.x + 24, pill.y + 10), size, 0, rl.Color(255, 199, 40, 255))

  def _render(self, rect: rl.Rectangle) -> None:
    super()._render(rect)

    if ui_state.torque_bar:
      torque_rect = rect
      if ui_state.developer_ui in (DeveloperUiState.BOTTOM, DeveloperUiState.BOTH):
        torque_rect = rl.Rectangle(rect.x, rect.y, rect.width, rect.height - get_bottom_dev_ui_offset())
      self._torque_bar.render(torque_rect)

    self.developer_ui.render(rect)
    if ui_state.show_gps_info:
      # between the launch/halt pills and the right edge's speed bump sign, V-ASM labels and developer UI
      self.gps_info_renderer.render(rect.x + rect.width - 210, rect.y + 24)
    self.road_name_renderer.render(rect)
    self.speed_limit_renderer.render(rect)
    self.speed_sign_renderer.render(rect)
    self._draw_bump(rect)
    self._draw_bump_no_gps(rect)
    self.smart_cruise_control_renderer.render(rect)
    self.long_assist_indicators_renderer.render(rect)
    self.turn_signal_controller.render(rect)
    if self.blind_spot_indicators is not None:
      self.blind_spot_indicators.render(rect)
    self.vasm_indicators.render(rect)
    self.detection_feeds.render(rect)
    self.circular_alerts_renderer.render(rect)
    self.rocket_fuel.render(rect, ui_state.sm)
