"""Strict default-off saved V-ASM observation settings; no legacy adoption."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from openpilot.starpilot.saved_source import read_saved
from openpilot.starpilot.spot_monitor.policy import Annotation, decode_annotation, encode_annotation


KEY = "VASMPreferences"
MAX_BYTES = 8192
DEFAULT_REGIONS_PATH = Path(__file__).with_name("default_regions.json")


@dataclass(frozen=True)
class Preferences:
  enabled: bool = False  # Master switch from Tweaks; a camera also needs its own switch and regions.
  annotation: Annotation | None = None  # Cabin camera regions.
  confidence: float = 0.85
  smooth_seconds: float = 0.3
  wide_annotation: Annotation | None = None  # Front wide road camera regions; version 3 only.
  # Per-camera switches from setup. None follows the master switch, which is how version 2 settings read.
  cabin_enabled: bool | None = None
  wide_enabled: bool | None = None

  def lane_flag(self, lane: str) -> bool:
    """This camera's own switch, ignoring the master: what setup shows."""
    flag = self.wide_enabled if lane == "front" else self.cabin_enabled
    return self.enabled if flag is None else flag

  def lane_enabled(self, lane: str) -> bool:
    """A camera runs only when the master, its own switch, and its own regions are all on."""
    regions = self.wide_annotation if lane == "front" else self.annotation
    return self.enabled and self.lane_flag(lane) and regions is not None


@dataclass(frozen=True)
class SavedPreferences:
  raw: bytes | None
  readable: bool
  valid: bool
  preferences: Preferences = Preferences()

  @property
  def fingerprint(self) -> str:
    if not self.valid:
      return ""
    # Unsaved settings fingerprint their effective defaults, so changing the shipped regions changes it too.
    return hashlib.sha256(self.raw if self.raw is not None else encode(self.preferences)).hexdigest()


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
  result: dict[str, object] = {}
  for key, value in pairs:
    if key in result:
      raise ValueError("duplicate V-ASM preference")
    result[key] = value
  return result


def decode(raw: bytes) -> Preferences | None:
  if type(raw) is not bytes or len(raw) > MAX_BYTES:
    return None
  try:
    data = json.loads(raw, object_pairs_hook=_unique,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite")))
    if type(data) is not dict or type(data.get("version")) is not int or data["version"] not in (1, 2, 3):
      return None
    expected = {"version", "enabled", "annotation", "confidence", "smoothSeconds"}
    if data["version"] == 3:
      expected = expected | {"wideAnnotation", "cabinEnabled", "wideEnabled"}
    if set(data) != expected or type(data["enabled"]) is not bool:
      return None
    confidence, smooth = data["confidence"], data["smoothSeconds"]
    if type(confidence) not in (int, float) or type(smooth) not in (int, float) or not math.isfinite(confidence) or \
       not math.isfinite(smooth) or not 0.2 <= confidence <= 1.0 or not 0.01 <= smooth <= 0.5:
      return None
    if data["version"] == 1:
      confidence, smooth = Preferences().confidence, Preferences().smooth_seconds
    cabin = _annotation(data["annotation"])
    if data["version"] == 3:
      wide = _annotation(data["wideAnnotation"])
      cabin_enabled, wide_enabled = data["cabinEnabled"], data["wideEnabled"]
      if type(cabin_enabled) is not bool or type(wide_enabled) is not bool:
        return None
    else:
      wide, cabin_enabled, wide_enabled = None, None, None  # Version 2 had one switch, which follows the master.
    if (cabin_enabled and cabin is None) or (wide_enabled and wide is None) or (data["enabled"] and cabin is None and wide is None):
      return None
    return Preferences(data["enabled"], cabin, float(confidence), float(smooth), wide, cabin_enabled, wide_enabled)
  except (UnicodeDecodeError, ValueError, TypeError, OverflowError, RecursionError):
    return None


def _annotation(value: Any) -> Annotation | None:
  if value is None:
    return None
  if type(value) is not dict:
    raise ValueError("Invalid V-ASM annotation")
  return decode_annotation(json.dumps(value, separators=(",", ":"), allow_nan=False).encode())


def encode(preferences: Preferences) -> bytes:
  if type(preferences) is not Preferences or type(preferences.enabled) is not bool or \
     preferences.cabin_enabled not in (None, True, False) or preferences.wide_enabled not in (None, True, False) or \
     (preferences.lane_flag("cabin") and preferences.annotation is None and preferences.cabin_enabled is True) or \
     (preferences.lane_flag("front") and preferences.wide_annotation is None and preferences.wide_enabled is True) or \
     (preferences.enabled and preferences.annotation is None and preferences.wide_annotation is None) or \
     type(preferences.confidence) not in (int, float) or \
     type(preferences.smooth_seconds) not in (int, float) or not math.isfinite(preferences.confidence) or \
     not math.isfinite(preferences.smooth_seconds) or not 0.2 <= preferences.confidence <= 1.0 or \
     not 0.01 <= preferences.smooth_seconds <= 0.5:
    raise ValueError("Invalid V-ASM preferences")
  annotation = json.loads(encode_annotation(preferences.annotation)) if preferences.annotation is not None else None
  payload = {"version": 2, "enabled": preferences.enabled, "annotation": annotation,
             "confidence": preferences.confidence, "smoothSeconds": preferences.smooth_seconds}
  # Settings that fit the version 2 shape keep its exact bytes; anything else needs version 3.
  # Store each camera's own switch, even while the master is off, so turning the master back on restores it.
  cabin_on = preferences.lane_flag("cabin") and preferences.annotation is not None
  wide_on = preferences.lane_flag("front") and preferences.wide_annotation is not None
  if preferences.wide_annotation is not None or wide_on or cabin_on != preferences.enabled:
    wide = json.loads(encode_annotation(preferences.wide_annotation)) if preferences.wide_annotation is not None else None
    payload = {**payload, "version": 3, "wideAnnotation": wide, "cabinEnabled": cabin_on, "wideEnabled": wide_on}
  raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
  if len(raw) > MAX_BYTES:
    raise ValueError("Oversized V-ASM preferences")
  return raw


@lru_cache(maxsize=1)
def default_annotation() -> Annotation:
  """Shipped camera regions, used until the user saves V-ASM settings. Warnings stay off by default."""
  return decode_annotation(DEFAULT_REGIONS_PATH.read_bytes())


def read_preferences(params: Any) -> SavedPreferences:
  raw, readable = read_saved(params, KEY, MAX_BYTES)
  if not readable:
    return SavedPreferences(raw, False, False)
  if raw is None:
    return SavedPreferences(None, True, True, Preferences(annotation=default_annotation()))
  preferences = _decoded(raw)
  return SavedPreferences(raw, True, preferences is not None, preferences or Preferences())


@lru_cache(maxsize=4)
def _decoded(raw: bytes) -> Preferences | None:
  """decode, once per distinct saved value: the runtime re-reads the setting after every inference to confirm it did
  not change, and the bytes are almost always the same. Shared: Preferences is frozen."""
  return decode(raw)


def enabled(params: Any, *, development: bool) -> bool:
  if not development:
    return False
  saved = read_preferences(params)
  return saved.readable and saved.valid and saved.preferences.enabled
