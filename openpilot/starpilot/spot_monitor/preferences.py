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


# Camera lanes: attribute, per-camera switch attribute, and saved keys. Cabin is the original camera.
LANE_FIELDS = {
  "cabin": ("annotation", "cabin_enabled", "annotation", "cabinEnabled"),
  "front": ("wide_annotation", "wide_enabled", "wideAnnotation", "wideEnabled"),  # Front wide road, unmirrored.
  "road": ("road_annotation", "road_enabled", "roadAnnotation", "roadEnabled"),  # Main narrow road, unmirrored.
}
LANES = tuple(LANE_FIELDS)


@dataclass(frozen=True)
class Preferences:
  enabled: bool = False  # Master switch from Tweaks; a camera also needs its own switch and regions.
  annotation: Annotation | None = None  # Cabin camera regions.
  confidence: float = 0.85  # Cabin confidence; the other cameras use their own when set.
  smooth_seconds: float = 0.3
  wide_annotation: Annotation | None = None  # Front wide road camera regions; version 3 and later.
  # Per-camera switches from setup. None follows the master switch, which is how version 2 settings read.
  cabin_enabled: bool | None = None
  wide_enabled: bool | None = None
  road_annotation: Annotation | None = None  # Main road camera regions; version 4 and later.
  road_enabled: bool | None = None
  # Per-camera confidence and confirm, version 5. None follows the cabin's values above.
  front_confidence: float | None = None
  front_smooth_seconds: float | None = None
  road_confidence: float | None = None
  road_smooth_seconds: float | None = None

  def regions(self, lane: str) -> Annotation | None:
    return getattr(self, LANE_FIELDS[lane][0])

  def lane_flag(self, lane: str) -> bool:
    """This camera's own switch, ignoring the master: what setup shows."""
    flag = getattr(self, LANE_FIELDS[lane][1])
    return self.enabled if flag is None else flag

  def lane_enabled(self, lane: str) -> bool:
    """A camera runs only when the master, its own switch, and its own regions are all on."""
    return self.enabled and self.lane_flag(lane) and self.regions(lane) is not None

  def tuning(self, lane: str) -> tuple[float, float]:
    """(confidence, confirm seconds) for one camera's warnings."""
    if lane == "cabin":
      return self.confidence, self.smooth_seconds
    confidence = getattr(self, f"{lane}_confidence")
    smooth = getattr(self, f"{lane}_smooth_seconds")
    return (self.confidence if confidence is None else confidence,
            self.smooth_seconds if smooth is None else smooth)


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


def _tuned(value: Any, *, confidence: bool) -> bool:
  if type(value) not in (int, float) or not math.isfinite(value):
    return False
  return 0.2 <= value <= 1.0 if confidence else 0.01 <= value <= 0.5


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
    if type(data) is not dict or type(data.get("version")) is not int or data["version"] not in (1, 2, 3, 4, 5):
      return None
    version = data["version"]
    expected = {"version", "enabled", "annotation", "confidence", "smoothSeconds"}
    if version >= 3:
      expected |= {"wideAnnotation", "cabinEnabled", "wideEnabled"}
    if version >= 4:
      expected |= {"roadAnnotation", "roadEnabled"}
    if version == 5:
      expected |= {"frontConfidence", "frontSmoothSeconds", "roadConfidence", "roadSmoothSeconds"}
    if set(data) != expected or type(data["enabled"]) is not bool:
      return None
    confidence, smooth = data["confidence"], data["smoothSeconds"]
    if not _tuned(confidence, confidence=True) or not _tuned(smooth, confidence=False):
      return None
    if version == 1:
      confidence, smooth = Preferences().confidence, Preferences().smooth_seconds
    fields: dict[str, Any] = {"enabled": data["enabled"], "annotation": _annotation(data["annotation"]),
                              "confidence": float(confidence), "smooth_seconds": float(smooth)}
    # Version 2 had one switch, which follows the master; later versions store each camera's own switch.
    if version >= 3:
      fields.update(cabin_enabled=data["cabinEnabled"], wide_enabled=data["wideEnabled"],
                    wide_annotation=_annotation(data["wideAnnotation"]))
    if version >= 4:
      fields.update(road_enabled=data["roadEnabled"], road_annotation=_annotation(data["roadAnnotation"]))
    if version == 5:
      tuned = {"frontConfidence": "front_confidence", "frontSmoothSeconds": "front_smooth_seconds",
               "roadConfidence": "road_confidence", "roadSmoothSeconds": "road_smooth_seconds"}
      for key, attr in tuned.items():
        if not _tuned(data[key], confidence="Confidence" in key):
          return None
        fields[attr] = float(data[key])
    for regions_attr, flag_attr, _, _ in LANE_FIELDS.values():
      flag = fields.get(flag_attr)
      if flag is not None and type(flag) is not bool:
        return None
      if flag and fields.get(regions_attr) is None:
        return None  # A camera switched on with no regions cannot run.
    if data["enabled"] and all(fields.get(LANE_FIELDS[lane][0]) is None for lane in LANES):
      return None
    return Preferences(**fields)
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
     not _tuned(preferences.confidence, confidence=True) or not _tuned(preferences.smooth_seconds, confidence=False):
    raise ValueError("Invalid V-ASM preferences")
  for lane in LANES:
    flag = getattr(preferences, LANE_FIELDS[lane][1])
    if flag not in (None, True, False) or (flag is True and preferences.regions(lane) is None):
      raise ValueError("Invalid V-ASM preferences")
    if lane != "cabin":
      for value, confidence in ((getattr(preferences, f"{lane}_confidence"), True),
                                (getattr(preferences, f"{lane}_smooth_seconds"), False)):
        if value is not None and not _tuned(value, confidence=confidence):
          raise ValueError("Invalid V-ASM preferences")
  if preferences.enabled and all(preferences.regions(lane) is None for lane in LANES):
    raise ValueError("Invalid V-ASM preferences")

  def regions_json(lane: str):
    regions = preferences.regions(lane)
    return json.loads(encode_annotation(regions)) if regions is not None else None

  payload = {"version": 2, "enabled": preferences.enabled, "annotation": regions_json("cabin"),
             "confidence": preferences.confidence, "smoothSeconds": preferences.smooth_seconds}
  # Store each camera's own switch, even while the master is off, so turning the master back on restores it.
  on = {lane: preferences.lane_flag(lane) and preferences.regions(lane) is not None for lane in LANES}
  tuned = any(getattr(preferences, attr) is not None for attr in
              ("front_confidence", "front_smooth_seconds", "road_confidence", "road_smooth_seconds"))
  # Settings that fit an older shape keep its exact bytes: version 2 (cabin), 3 (+front), 4 (+road), 5 (+tuning).
  if tuned:
    version = 5
  elif preferences.road_annotation is not None or on["road"] or preferences.road_enabled is not None:
    version = 4
  elif preferences.wide_annotation is not None or on["front"] or on["cabin"] != preferences.enabled:
    version = 3
  else:
    version = 2
  if version >= 3:
    payload |= {"version": version, "wideAnnotation": regions_json("front"), "cabinEnabled": on["cabin"],
                "wideEnabled": on["front"]}
  if version >= 4:
    payload |= {"roadAnnotation": regions_json("road"), "roadEnabled": on["road"]}
  if version == 5:
    payload |= {"frontConfidence": preferences.tuning("front")[0], "frontSmoothSeconds": preferences.tuning("front")[1],
                "roadConfidence": preferences.tuning("road")[0], "roadSmoothSeconds": preferences.tuning("road")[1]}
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
