"""V-Tracker's own settings, and the rule that only one of V-Tracker and V-ASM runs: both need the whole DSP.

Turning one on turns the other off. Should both still be on, V-Tracker runs.
"""
from collections.abc import Callable
from dataclasses import replace
import hashlib
from typing import Any

from openpilot.starpilot.spot_monitor.actions import commit
from openpilot.starpilot.spot_monitor.display import HIDE_CONFIDENCE_KEY, HIDE_DEBUG_KEY, HIDE_INDICATORS_KEY
from openpilot.starpilot.spot_monitor.preferences import encode, read_preferences

KEY = "VTracker"
OLD_KEY = "VASMTracker"  # When the tracker was a mode of V-ASM. Only `migrate` reads it.
# Unset means shown.
HIDE_CARS_KEY = "VTrackerHideCars"
HIDE_TRACKER_CONFIDENCE_KEY = "VTrackerHideConfidence"
HIDE_STATUS_KEY = "VTrackerHideStatus"
FINGERPRINT = hashlib.sha256(b"V-Tracker").hexdigest()  # Marks its messages. None of its settings change what it sees.


def enabled(params: Any) -> bool:
  return params.get_bool(KEY)


def shown(params: Any, hide_key: str) -> bool:
  return not params.get_bool(hide_key)


def set_shown(params: Any, hide_key: str, show: bool) -> None:
  params.put_bool(hide_key, not show)


def _set_vasm(params: Any, on: bool, parked: Callable[[], bool]) -> bool:
  """V-ASM's main switch alone; its regions and tuning stay as saved."""
  saved = read_preferences(params)
  if not (saved.readable and saved.valid):
    return False
  if saved.preferences.enabled == on:
    return True
  try:
    raw = encode(replace(saved.preferences, enabled=on))
  except ValueError:  # No camera regions to switch on.
    return False
  return commit(params, raw, saved.raw, parked).verified


def switch_tracker(params: Any, on: bool, parked: Callable[[], bool]) -> None:
  if not parked():
    return
  params.put_bool(KEY, on, block=True)
  if on:
    _set_vasm(params, False, parked)


def switch_vasm(params: Any, on: bool, parked: Callable[[], bool]) -> None:
  if parked() and _set_vasm(params, on, parked) and on:
    params.put_bool(KEY, False, block=True)


def migrate(params: Any) -> bool:
  """Once: the tracker ran when both V-ASM and its tracker mode were on. Keep what ran, and what was hidden. True if it ran."""
  if params.get(KEY) is not None:
    return False
  ran = params.get_bool(OLD_KEY) and read_preferences(params).preferences.enabled
  if ran:
    for old, new in ((HIDE_INDICATORS_KEY, HIDE_CARS_KEY), (HIDE_CONFIDENCE_KEY, HIDE_TRACKER_CONFIDENCE_KEY), (HIDE_DEBUG_KEY, HIDE_STATUS_KEY)):
      params.put_bool(new, params.get_bool(old), block=True)
    _set_vasm(params, False, lambda: True)
  params.put_bool(KEY, ran, block=True)
  return ran
