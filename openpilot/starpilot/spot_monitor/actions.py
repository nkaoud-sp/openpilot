"""Offroad-only settings writes for the native sunnypilot editor."""
from openpilot.starpilot.spot_monitor.preferences import KEY, Preferences, encode, read_preferences


def save(params, preferences: Preferences, expected: bytes | None, *, offroad: bool) -> None:
  if not offroad or not params.get_bool("IsOffroad"):
    raise ValueError("Park and turn the vehicle off before saving")
  current = read_preferences(params)
  if not current.readable or current.raw != expected:
    raise ValueError("Settings changed; close and reopen setup")
  params.put(KEY, encode(preferences), block=True)
