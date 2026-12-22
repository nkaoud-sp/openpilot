import json
import tempfile
import unittest
from dataclasses import replace

from openpilot.common.params import Params
from openpilot.starpilot.spot_monitor.preferences import (KEY, Preferences, default_annotation, encode, enabled,
                                                          read_preferences)
from openpilot.starpilot.spot_monitor.policy import decode_annotation
from openpilot.starpilot.ui.feature_settings_state import FeatureSettingsRequest
from openpilot.starpilot.ui.vasm_owner import ENABLED, VASMOwner


class DefaultRegionsTest(unittest.TestCase):
  def setUp(self):
    self.params = Params(tempfile.mkdtemp())

  def test_unsaved_settings_use_shipped_regions_with_warnings_off(self):
    saved = read_preferences(self.params)
    self.assertTrue(saved.readable and saved.valid)
    self.assertIsNone(saved.raw)
    self.assertFalse(saved.preferences.enabled)
    self.assertEqual(saved.preferences.annotation, default_annotation())
    self.assertEqual(saved.preferences.annotation.configured_sides, ("left", "right"))
    self.assertFalse(enabled(self.params, development=True))
    self.assertTrue(saved.fingerprint)

  def test_saved_document_overrides_defaults(self):
    custom = decode_annotation(json.dumps({"version": 1, "width": 1928, "height": 1208,
                                           "poly_left": [[10, 10], [200, 10], [200, 200]], "poly_right": []}))
    self.params.put(KEY, json.loads(encode(Preferences(False, custom))), block=True)
    saved = read_preferences(self.params)
    self.assertEqual(saved.preferences.annotation, custom)
    self.assertEqual(saved.preferences.annotation.configured_sides, ("left",))

  def test_enabling_from_defaults_saves_the_regions(self):
    owner = VASMOwner(self.params, lambda: True)
    ok = owner.apply(FeatureSettingsRequest(key=ENABLED, expected=None, value="On", confirmation=True))
    self.assertTrue(ok)
    saved = read_preferences(self.params)
    self.assertTrue(saved.preferences.enabled)
    self.assertEqual(saved.preferences.annotation, default_annotation())
    self.assertTrue(enabled(self.params, development=True))

  def test_fingerprint_tracks_effective_settings(self):
    before = read_preferences(self.params).fingerprint
    self.params.put(KEY, json.loads(encode(replace(Preferences(False, default_annotation()), confidence=0.9))), block=True)
    self.assertNotEqual(before, read_preferences(self.params).fingerprint)


if __name__ == "__main__":
  unittest.main()
