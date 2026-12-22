"""Vehicle-specific starting regions traced from the owner's raw 1928x1208 DM frame.

These are editable setup defaults, not evidence that either adjacent lane is clear.
Camera coordinates are unmirrored; the editor performs the display conversion.
The source photograph is deliberately not bundled in the repository.
"""
import json

from openpilot.starpilot.spot_monitor.policy import decode_annotation
from openpilot.starpilot.spot_monitor.preferences import Preferences, SavedPreferences


DEFAULT_REGIONS = {
  "version": 1,
  "width": 1928,
  "height": 1208,
  "poly_left": [[155, 578], [245, 460], [335, 375], [430, 330], [535, 307],
                [492, 493], [398, 541], [300, 599], [205, 665], [140, 718]],
  "poly_right": [[1430, 310], [1515, 326], [1595, 365], [1680, 422],
                 [1755, 500], [1790, 562], [1815, 650], [1710, 583],
                 [1600, 531], [1472, 486]],
}


def default_preferences() -> Preferences:
  return Preferences(annotation=decode_annotation(json.dumps(DEFAULT_REGIONS)))


def setup_preferences(saved: SavedPreferences) -> Preferences:
  # Never overwrite a saved annotation, an intentional clear, or malformed settings.
  # No persistent write or enablement occurs simply by opening the editor.
  if saved.readable and saved.valid and saved.raw is None:
    return default_preferences()
  return saved.preferences
