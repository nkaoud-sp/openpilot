"""Optional: the last speed limit sign, plus a little, as openpilot's max speed.

The driver's own set speed always stays the upper limit: a sign can only hold us below it. Signs read clearly in this
drive count, and limits remembered from earlier drives (memory.py).
"""

from openpilot.common.constants import CV

KEY = "SpeedSignMaxSpeed"
READING_KEY = "ReadSpeedSigns"  # Without the reader the last sign would stay for good.
OFFSET_KEY = "SpeedSignOffsetKph"
MIN_OFFSET_KPH, MAX_OFFSET_KPH = -10, 10
UNSET = 255.0  # m/s: nothing to hold us below.
MOST_DROP = 0.5  # A limit under half our speed is ignored: more likely misread, or meant for an exit.
SETTLED_SECONDS = 2.0  # A set speed raised after this long, while a sign holds us below it, means: ignore that sign.
PARAM_FRAMES = 20
V_CRUISE_UNSET = 255


class SignMaxSpeed:
  def __init__(self, params, available: bool, dt: float):
    """`available`: the car follows the planner's speed, by openpilot's pedals or by its cruise buttons."""
    self.params, self.available, self.dt = params, available, dt
    self.frame = 0
    self.on = False
    self._reset()

  def _reset(self) -> None:
    self.dismissed_id = ""
    self.signs: int | None = None  # Read so far, as counted by the reader.
    self.limit = 0  # km/h: of that sign.
    self.ignored = 0  # km/h: the limit the driver chose to pass. It does not come back from memory a moment later.
    self._new_engagement()

  def _new_engagement(self) -> None:
    self.now = 0.0  # The same, but only while engaged.
    self.set_speed: float | None = None
    self.settled = 0.0  # Seconds since the driver last changed the set speed.

  def _read_sign(self, state, v_ego: float) -> None:
    # Just switched on: the last sign counts only while it still applies.
    if state.dismissedId != self.dismissed_id:
      self.dismissed_id = state.dismissedId
      if self.limit == state.dismissedKph:
        self.limit = 0
    new = state.steadySigns != self.signs if self.signs is not None else state.limitKph == state.steadyKph and not state.remembered
    self.signs = state.steadySigns
    if new and state.steadyKph:
      self.ignored = 0
      self._follow(state.steadyKph, v_ego)
    elif state.remembered and state.limitKph != self.ignored:
      self.ignored = 0
      self._follow(state.limitKph, v_ego)

  def _follow(self, limit: int, v_ego: float) -> None:
    if limit * CV.KPH_TO_MS >= MOST_DROP * v_ego:
      self.limit = limit

  def update(self, sm, engaged: bool, v_ego: float) -> float:
    """The speed to stay below in m/s, or UNSET."""
    if self.frame % PARAM_FRAMES == 0:
      self.on = self.available and self.params.get_bool(READING_KEY) and self.params.get_bool(KEY)
      if self.on:
        offset = self.params.get(OFFSET_KEY, return_default=True)
        self.offset_kph = max(MIN_OFFSET_KPH, min(offset, MAX_OFFSET_KPH))
    self.frame += 1
    if not self.on:
      self._reset()
      return UNSET
    if sm.updated["speedSignState"]:
      self._read_sign(sm["speedSignState"], v_ego)

    set_kph = sm["carState"].vCruise
    if not engaged or not 0 < set_kph < V_CRUISE_UNSET:
      self._new_engagement()
      return UNSET
    target = (self.limit + self.offset_kph) * CV.KPH_TO_MS if self.limit else 0.0
    set_speed = set_kph * CV.KPH_TO_MS
    self.settled += self.dt
    if self.set_speed is not None and round(set_kph) != round(self.set_speed * CV.MS_TO_KPH):
      if set_speed > self.set_speed > target > 0 and self.settled >= SETTLED_SECONDS:
        self.ignored, self.limit = self.limit, 0
        target = 0.0  # Until the next sign, or a different remembered limit.
      self.settled = 0.0
    self.set_speed = set_speed

    # Without a newer sign the last one stays, also after a turn: the set speed may be far too fast for the new road.
    # Slowing down is gentle: the planner's cruise control brakes with at most 0.5 m/s^2.
    self.now = target
    return self.now or UNSET


def shown_max_kph(set_kph: float, sm) -> float:
  """The MAX on the screen: the set speed, or the lower one a sign gives while openpilot drives by it."""
  sign_kph = sm["longitudinalPlanSP"].speedSignMax * CV.MS_TO_KPH
  return min(set_kph, sign_kph) if sign_kph > 0 and sm.valid["longitudinalPlanSP"] and sm["carControl"].enabled else set_kph
