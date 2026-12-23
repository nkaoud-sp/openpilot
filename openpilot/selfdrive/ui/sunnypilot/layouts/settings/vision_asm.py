"""Parked camera polygon setup for StarPilot Vision-ASM: cabin or unmirrored front wide road camera."""
from dataclasses import replace

import raylib_nb as rl

from openpilot.cereal.visionipc import VisionStreamType
from openpilot.selfdrive.ui.onroad.cameraview import CameraView
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.starpilot.spot_monitor.actions import commit
from openpilot.starpilot.spot_monitor.editor import AnnotationDraft
from openpilot.starpilot.spot_monitor.preferences import LANES, default_annotation, encode, read_preferences
from openpilot.system.ui.lib.application import gui_app, TextAlignment
from openpilot.system.ui.widgets import Widget
from openpilot.system.ui.widgets.label import gui_label


class VisionASMSetup(Widget):
  def __init__(self):
    super().__init__()
    self.cabin_camera = CameraView("camerad", VisionStreamType.VISION_STREAM_CABIN)
    self.front_camera = CameraView("camerad", VisionStreamType.VISION_STREAM_WIDE_ROAD)
    self.road_camera = CameraView("camerad", VisionStreamType.VISION_STREAM_NARROW_ROAD)
    self.lane = "cabin"
    self.saved = read_preferences(ui_state.params)
    self._load_drafts()  # Defaults already apply when nothing is saved.
    self.side = "left"
    self.message = self._intro()
    self.camera_rect = rl.Rectangle(0, 0, 0, 0)
    self.image_rect = rl.Rectangle(0, 0, 0, 0)
    self.buttons = []
    self.previous_driver_view = False

  @property
  def covers_screen(self):
    return True

  @property
  def camera(self) -> CameraView:
    return {"cabin": self.cabin_camera, "front": self.front_camera, "road": self.road_camera}[self.lane]

  @property
  def draft(self) -> AnnotationDraft:
    return self.drafts[self.lane]

  def _load_drafts(self) -> None:
    # Each camera's draft holds the other camera's saved regions, so saving one never erases the other.
    self.drafts = {lane: AnnotationDraft(self.saved.preferences, lane) for lane in LANES}

  def _intro(self) -> str:
    if self.lane == "front":
      return "Tap the front corner windows (3-32 points). Not mirrored. Enable switch is for this camera."
    if self.lane == "road":
      return "Tap the road-view side windows (3-32 points). Not mirrored. Enable switch is for this camera."
    return "Tap the side window (3-32 points). Mirrored preview. Enable switch is for this camera."

  def show_event(self):
    self.saved = read_preferences(ui_state.params)
    self.lane = "cabin"
    self._load_drafts()
    self.previous_driver_view = ui_state.params.get_bool("IsDriverViewEnabled")
    self.message = self._intro()
    if ui_state.is_offroad():
      ui_state.params.put_bool("IsDriverViewEnabled", True, block=True)

  def hide_event(self):
    ui_state.params.put_bool("IsDriverViewEnabled", self.previous_driver_view, block=True)
    self.cabin_camera.frame = None
    self.front_camera.frame = None
    self.road_camera.frame = None

  def _render(self, rect):
    if not ui_state.is_offroad():
      gui_app.pop_widget()
      return
    rl.draw_rectangle_rec(rect, rl.BLACK)
    gui_label(rl.Rectangle(rect.x + 15, rect.y, rect.width - 30, 70), self.message, font_size=28)
    self.camera_rect = rl.Rectangle(rect.x, rect.y + 70, rect.width, max(1, rect.height - 250))
    self.camera.render(self.camera_rect)
    frame = self.camera.frame
    if frame is not None:
      matrix = self.camera._calc_frame_matrix(self.camera_rect)
      w, h = self.camera_rect.width * matrix[0, 0], self.camera_rect.height * matrix[1, 1]
      self.image_rect = rl.Rectangle(rect.x + (rect.width - w) / 2, self.camera_rect.y + (self.camera_rect.height - h) / 2, w, h)
      for side, points in self.draft.points.items():
        color = rl.YELLOW if side == self.side else rl.GREEN
        vertices = [rl.Vector2(self.image_rect.x + x * w, self.image_rect.y + y * h) for x, y in points]
        for point in vertices:
          rl.draw_circle_v(point, 7, color)
        for i in range(len(vertices)):
          if len(vertices) > 1:
            rl.draw_line_ex(vertices[i - 1], vertices[i], 3, color)
    else:
      self.image_rect = rl.Rectangle(0, 0, 0, 0)
      gui_label(self.camera_rect, f"Waiting for {self.lane} camera", font_size=40, alignment=TextAlignment.CENTER)
    labels = [f"{'* ' if self.side == 'left' else ''}Left window", f"{'* ' if self.side == 'right' else ''}Right window",
              "Undo", "Clear side", "Clear both", f"{self.lane.title()}: {'On' if self.draft.enabled else 'Off'}",
              f"Confidence: {self.draft.confidence:.2f}", f"Confirm: {self.draft.confirmation:.2f}s", "Save", "Close",
              "Load preset", f"Camera: {self.lane.title()}"]
    self.buttons = []
    for i, label in enumerate(labels):
      button = rl.Rectangle(rect.x + (i % 6) * rect.width / 6 + 4, rect.y + rect.height - 170 + (i // 6) * 85,
                            rect.width / 6 - 8, 75)
      self.buttons.append(button)
      rl.draw_rectangle_rounded(button, 0.15, 8, rl.DARKGRAY)
      gui_label(button, label, font_size=28, alignment=TextAlignment.CENTER)

  def _handle_mouse_release(self, pos):
    if not ui_state.is_offroad():
      return
    point = rl.Vector2(pos.x, pos.y)
    for index, button in enumerate(self.buttons):
      if rl.check_collision_point_rec(point, button):
        self._action(index)
        return
    if self.camera.frame is not None and rl.check_collision_point_rec(point, self.image_rect):
      points = self.draft.points[self.side]
      if len(points) < 32:
        points.append(((pos.x - self.image_rect.x) / self.image_rect.width,
                       (pos.y - self.image_rect.y) / self.image_rect.height))

  def _action(self, index):
    if index in (0, 1):
      self.side = "left" if index == 0 else "right"
    elif index == 11:
      self.lane = LANES[(LANES.index(self.lane) + 1) % len(LANES)]
      self.side = "left"
      self.message = self._intro()
    elif index == 2 and self.draft.points[self.side]:
      self.draft.points[self.side].pop()
    elif index == 3:
      self.draft.points[self.side].clear()
    elif index == 4:
      self.draft.points = {"left": [], "right": []}
      self.draft.enabled = False
    elif index == 5:
      self.draft.enabled = not self.draft.enabled
    elif index == 6:
      self.draft.confidence = 0.2 if self.draft.confidence >= 1.0 else min(1.0, round(self.draft.confidence + 0.05, 2))
    elif index == 7:
      self.draft.confirmation = 0.05 if self.draft.confirmation >= 0.5 else min(0.5, round(self.draft.confirmation + 0.05, 2))
    elif index == 8:
      frame = self.camera.frame
      if frame is None and self.draft.enabled:
        self.message = "Wait for the cabin camera before saving."
        return
      try:
        dimensions = frame or self.saved.preferences.regions(self.lane)
        width, height = (dimensions.width, dimensions.height) if dimensions else (1928, 1208)
        preferences = self.draft.preferences(width, height)
        if not ui_state.is_offroad():
          raise ValueError("Park and turn the vehicle off before saving")
        result = commit(ui_state.params, encode(preferences), self.saved.raw, ui_state.is_offroad)
        if not result.committed:
          raise ValueError("Settings changed; close and reopen setup")
        self.saved = read_preferences(ui_state.params)
        self._load_drafts()
        self.message = f"Saved {self.lane} regions. Warnings appear while driving; enable Show Blind Spot Warnings."
      except (ValueError, OSError, RuntimeError) as error:
        self.message = str(error)
    elif index == 9:
      gui_app.pop_widget()
    elif index == 10:
      if self.lane != "cabin":
        self.message = f"No vehicle preset for the {self.lane} camera; tap its windows, then Save."
        return
      # Only the cabin regions and its switch change; the other cameras stay as saved.
      preset = replace(self.saved.preferences, annotation=default_annotation(), cabin_enabled=False)
      self.drafts["cabin"] = AnnotationDraft(preset, "cabin")
      self.message = "Vehicle preset loaded, disabled. Check both outlines on the live image, then enable and Save."
