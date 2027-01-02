"""Optional: the last speed limit sign, plus a little, as openpilot's max speed.

The driver's own set speed always stays the upper limit: a sign can only hold us below it. Signs read clearly in this
drive count, and limits remembered from earlier drives (memory.py), but none that the driver ignores.

Driving faster than that with the accelerator sets the sign aside until the next one: the speed reached is the max speed then.
"""

from openpilot.common.constants import CV

KEY = "SpeedSignMaxSpeed"
READING_KEY = "ReadSpeedSigns"  # Without the reader the last sign would stay for good.
OVER_KPH = 5
UNSET = 255.0  # m/s: nothing to hold us below.
MOST_DROP = 0.5  # A limit under half our speed is ignored: more likely misread, or meant for an exit.
SETTLED_SECONDS = 2.0  # A set speed raised after this long, while a sign holds us below it, means: ignore that sign.
PEDAL_KPH, PEDAL_SECONDS = 2, 0.5  # Faster than the sign's max by this, on the pedal for this long: the driver means it.
MOST_BEFORE = 5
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
    self.signs: int | None = None  # Read so far, as counted by the reader.
    self.dismissals: int | None = None  # Signs the driver touched away, as counted by the reader.
    self.target = 0.0  # m/s: where the last sign puts the max speed, 0 for nowhere.
    self.before: list[int] = []  # km/h: the limits before it. They count again when the driver ignores or deletes it.
    self.by_pedal = False  # The target is the speed the driver chose with the accelerator instead.
    self.limit = 0  # km/h: of that sign.
    self.ignored = 0  # km/h: the limit the driver chose to pass. It does not come back from memory a moment later.
    self._new_engagement()

  def _new_engagement(self) -> None:
    self.now = 0.0  # The same, but only while engaged.
    self.set_speed: float | None = None
    self.settled = 0.0  # Seconds since the driver last changed the set speed.
    self.pedal_for: float | None = None  # Seconds on the accelerator, None when not, or when a sign came meanwhile.
    self.pedal_speed = 0.0
    self.pedal = False
    if self.by_pedal:  # The sign counts again after the brake.
      self.by_pedal, self.ignored, self.target = False, 0, (self.limit + OVER_KPH) * CV.KPH_TO_MS

  def _read_sign(self, state, v_ego: float) -> None:
    if self.dismissals is not None and state.dismissals > self.dismissals and state.dismissedKph == self.limit:
      self._go_back(v_ego)
    self.dismissals = state.dismissals
    # Just switched on: the last sign counts only while it still applies.
    new = state.steadySigns != self.signs if self.signs is not None else state.limitKph == state.steadyKph and not state.remembered
    self.signs = state.steadySigns
    if new and state.steadyKph:
      self.ignored = 0
      self._follow(state.steadyKph, v_ego)
    elif state.remembered and state.limitKph != self.ignored:
      self.ignored = 0
      self._follow(state.limitKph, v_ego)

  def _follow(self, limit: int, v_ego: float) -> None:
    if limit * CV.KPH_TO_MS < MOST_DROP * v_ego:
      return
    if self.target and limit != self.limit:
      self.before = (self.before + [self.limit])[-MOST_BEFORE:]
    if limit != self.limit or self.by_pedal or not self.target:
      self.pedal_for = None  # Already on the accelerator: that was not about this sign.
    self.limit, self.target, self.by_pedal = limit, (limit + OVER_KPH) * CV.KPH_TO_MS, False

  def _go_back(self, v_ego: float) -> None:
    """To the limit before this one, as if its sign was not there."""
    self.limit, self.ignored, self.target, self.by_pedal = 0, 0, 0.0, False
    while self.before and not self.target:
      self._follow(self.before.pop(), v_ego)

  def _watch_pedal(self, pressed: bool, v_ego: float) -> None:
    if pressed:
      if not self.pedal:
        self.pedal_for = 0.0
      if self.pedal_for is not None:
        self.pedal_for += self.dt
      self.pedal_speed = v_ego
    elif self.pedal_for is not None:
      if self.target and self.pedal_for >= PEDAL_SECONDS and self.pedal_speed > self.target + PEDAL_KPH * CV.KPH_TO_MS:
        self.ignored, self.by_pedal = self.limit, True  # Until the next sign, or a different remembered limit.
        self.target = round(self.pedal_speed * CV.MS_TO_KPH) * CV.KPH_TO_MS
      self.pedal_for = None
    self.pedal = pressed

  def update(self, sm, engaged: bool, v_ego: float) -> float:
    """The speed to stay below in m/s, or UNSET."""
    if self.frame % PARAM_FRAMES == 0:
      self.on = self.available and self.params.get_bool(READING_KEY) and self.params.get_bool(KEY)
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
    set_speed = set_kph * CV.KPH_TO_MS
    self.settled += self.dt
    if self.set_speed is not None and round(set_kph) != round(self.set_speed * CV.MS_TO_KPH):
      if set_speed > self.set_speed > self.target > 0 and self.settled >= SETTLED_SECONDS:
        self.ignored, self.target, self.by_pedal, self.before = self.limit, 0.0, False, []  # Until the next sign, or a different remembered limit.
      self.settled = 0.0
    self.set_speed = set_speed

    self._watch_pedal(sm["carState"].gasPressed, sm["carState"].vEgo)

    # Without a newer sign the last one stays, also after a turn: the set speed may be far too fast for the new road.
    # Slowing down is gentle: the planner's cruise control brakes with at most 0.5 m/s^2.
    self.now = self.target
    return self.now or UNSET


def shown_max_kph(set_kph: float, sm) -> float:
  """The MAX on the screen: the set speed, or the lower one a sign gives while openpilot drives by it."""
  sign_kph = sm["longitudinalPlanSP"].speedSignMax * CV.MS_TO_KPH
  return min(set_kph, sign_kph) if sign_kph > 0 and sm.valid["longitudinalPlanSP"] and sm["carControl"].enabled else set_kph
