from types import SimpleNamespace

import numpy as np

from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import T_DIFFS, T_IDXS, LongitudinalMpc, get_park_assist_offset
from openpilot.selfdrive.controls.lib.longitudinal_planner import (
  LAUNCH_DONE, LAUNCH_LAUNCHING, LAUNCH_READY, LongitudinalPlanner,
)


def build_sm(v_ego=0.0, lead_v=0.0, d_rel=5.0, lead_present=True, brake=False, gas=False):
  return {
    'carState': SimpleNamespace(vEgo=v_ego, brakePressed=brake, gasPressed=gas),
    'radarState': SimpleNamespace(leadOne=SimpleNamespace(present=lead_present, vLead=lead_v, dRel=d_rel)),
  }


def build_planner(enabled=True, eagerness=7, state=LAUNCH_READY):
  planner = LongitudinalPlanner.__new__(LongitudinalPlanner)
  planner.launch_assist = enabled
  planner.launch_eagerness = eagerness
  planner.launch_state = state
  return planner


class TestLaunchAssist(OpenpilotTestCase):
  def test_eagerness_threshold(self):
    self.assertFalse(build_planner(eagerness=1).launch_assist_ready(build_sm(lead_v=1.0)))

    planner = build_planner(eagerness=10)
    self.assertTrue(planner.launch_assist_ready(build_sm(lead_v=0.3)))
    self.assertEqual(planner.launch_state, LAUNCH_LAUNCHING)

  def test_driver_input_blocks_launch(self):
    self.assertFalse(build_planner(eagerness=10).launch_assist_ready(build_sm(lead_v=1.0, brake=True)))
    self.assertFalse(build_planner(eagerness=10).launch_assist_ready(build_sm(lead_v=1.0, gas=True)))

  def test_launch_lifecycle(self):
    planner = build_planner(eagerness=10)
    self.assertTrue(planner.launch_assist_ready(build_sm(lead_v=0.3)))
    self.assertFalse(planner.launch_assist_ready(build_sm(v_ego=0.6, lead_v=0.3)))
    self.assertEqual(planner.launch_state, LAUNCH_DONE)

    self.assertFalse(planner.launch_assist_ready(build_sm(lead_v=0.0)))
    self.assertEqual(planner.launch_state, LAUNCH_READY)

  def test_disabled_resets_state(self):
    planner = build_planner(enabled=False, state=LAUNCH_DONE)
    self.assertFalse(planner.launch_assist_ready(build_sm(lead_v=2.0)))
    self.assertEqual(planner.launch_state, LAUNCH_READY)


class TestHaltAssist(OpenpilotTestCase):
  def test_full_offset_at_low_speed(self):
    self.assertAlmostEqual(get_park_assist_offset(0.0, 2.8), 3.2)
    self.assertAlmostEqual(get_park_assist_offset(2.0, 2.8), 3.2)

  def test_offset_fades_with_speed(self):
    self.assertAlmostEqual(get_park_assist_offset(3.0, 2.8), 1.6)
    self.assertAlmostEqual(get_park_assist_offset(4.0, 2.8), 0.0)

  def test_invalid_or_default_gap_has_no_offset(self):
    self.assertAlmostEqual(get_park_assist_offset(0.0, 6.0), 0.0)
    self.assertAlmostEqual(get_park_assist_offset(0.0, 7.0), 0.0)


class TestAssistIndicators(OpenpilotTestCase):
  def build(self, launch=False, halt=False):
    planner = LongitudinalPlanner.__new__(LongitudinalPlanner)
    planner.launch_assist_active = launch
    planner.mpc = SimpleNamespace(park_assist_active=halt)
    return planner

  def test_indicators_follow_active_assists(self):
    planner = self.build(launch=True, halt=True)
    planner.update_assist_indicators(True)
    self.assertTrue(planner.launch_assist_indicator)
    self.assertTrue(planner.halt_assist_indicator)

    planner = self.build()
    planner.update_assist_indicators(True)
    self.assertFalse(planner.launch_assist_indicator)
    self.assertFalse(planner.halt_assist_indicator)

  def test_indicators_hidden_when_longitudinal_not_engaged(self):
    planner = self.build(launch=True, halt=True)
    planner.update_assist_indicators(False)
    self.assertFalse(planner.launch_assist_indicator)
    self.assertFalse(planner.halt_assist_indicator)


class TestRadarOnlyLead(OpenpilotTestCase):
  def test_planner_withholds_model(self):
    planner = LongitudinalPlanner.__new__(LongitudinalPlanner)
    sm = {'modelV2': object()}
    planner.radar_only_lead = False
    self.assertIs(planner.lead_model(sm), sm['modelV2'])
    planner.radar_only_lead = True
    self.assertIsNone(planner.lead_model(sm))

  def test_radar_only_matches_pre_fusion_extrapolation(self):
    mpc = LongitudinalMpc.__new__(LongitudinalMpc)
    mpc.x0 = np.array([0.0, 15.0, 0.0])
    radar_lead = SimpleNamespace(present=True, dRel=40.0, vLead=12.0, aLeadK=-1.0, aLeadTau=1.5, modelProb=0.9)
    # the model predicts the lead braking much harder than radar sees
    model_lead = SimpleNamespace(a=[-3.0] * 6)

    # the pre-1.0 extrapolate_lead: radar acceleration decaying to zero
    a_traj = -1.0 * np.exp(-1.5 * (T_IDXS**2) / 2.)
    v_traj = np.clip(12.0 + np.cumsum(T_DIFFS * a_traj), 0.0, 1e8)
    expected = np.column_stack((40.0 + np.cumsum(T_DIFFS * v_traj), v_traj))

    np.testing.assert_allclose(mpc.process_lead(None, radar_lead), expected)
    self.assertFalse(np.allclose(mpc.process_lead(model_lead, radar_lead), expected))
