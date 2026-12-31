#!/usr/bin/env python3
import numpy as np

import openpilot.cereal.messaging as messaging
from opendbc.car.interfaces import ACCEL_MIN, ACCEL_MAX
from openpilot.common.constants import CV
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.controls.lib.accel_boost import AccelBoost
from openpilot.selfdrive.controls.lib.curve_speed import CurveSpeed
from openpilot.selfdrive.controls.lib.longcontrol import LongCtrlState
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import LongitudinalMpc, LongitudinalPlanSource
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import DYNAMIC_T_FOLLOW_MIN, DYNAMIC_T_FOLLOW_MAX, DYNAMIC_T_FOLLOW_CURVE
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import PARK_MODE_ALL_LOW_SPEED, STOP_DISTANCE
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import T_IDXS as T_IDXS_MPC
from openpilot.selfdrive.controls.lib.drive_helpers import CONTROL_N, get_accel_from_plan, should_stop
from openpilot.selfdrive.car.cruise import V_CRUISE_MAX, V_CRUISE_UNSET
from openpilot.common.swaglog import cloudlog

from openpilot.sunnypilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlannerSP

J_CRUISE_VALS = [1.6, 1.2, 0.8, 0.6]
J_CRUISE_BP = [0., 10.0, 25., 40.]
A_CRUISE_MIN = -0.5
A_FORCE_DECEL_MIN = -1.2  # unresponsive driver, soft disable
CONTROL_N_T_IDX = ModelConstants.T_IDXS[:CONTROL_N]

# Lead-departure launch assist: when stopped behind a lead that pulls away,
# defer to the radar-based MPC so the car launches sooner. The MPC still owns
# the safe gap and the assist never overrides brake or gas.
LAUNCH_MAX_EGO_SPEED = 0.5
LAUNCH_MIN_DREL = 2.0
LAUNCH_VLEAD_BP = [1, 10]
LAUNCH_VLEAD_V = [1.5, 0.2]
LAUNCH_READY, LAUNCH_LAUNCHING, LAUNCH_DONE = 0, 1, 2


def get_cruise_accel(v_cruise, v_ego, a_cruise_prev, a_target_prev, dt, a_min=A_CRUISE_MIN):
  target_accel = np.clip(v_cruise - v_ego, a_min, ACCEL_MAX)
  j_cruise = np.interp(v_ego, J_CRUISE_BP, J_CRUISE_VALS)
  target_accel = float(np.clip(target_accel, min(a_cruise_prev, a_target_prev) - j_cruise * dt, a_cruise_prev + j_cruise * dt))

  return target_accel


class LongitudinalPlanner(LongitudinalPlannerSP):
  def __init__(self, CP, CP_SP, init_v=0.0, init_a=0.0, dt=DT_MDL):
    self.CP = CP
    self.mpc = LongitudinalMpc(dt=dt)
    LongitudinalPlannerSP.__init__(self, self.CP, CP_SP, self.mpc)
    self.fcw = False
    self.dt = dt
    self.accel_boost = AccelBoost()
    self.curve_speed = CurveSpeed(dt)

    self.v_desired_filter = FirstOrderFilter(init_v, 2.0, self.dt)
    self.a_cruise = init_a
    self.output_a_target = init_a
    self.output_should_stop = False
    self.params = Params()
    self.param_read_frame = 0
    self.launch_assist = False
    self.launch_eagerness = 7
    self.launch_assist_active = False
    self.launch_assist_latched = False
    self.launch_state = LAUNCH_READY
    self.dynamic_follow = False
    self.dynamic_follow_min = DYNAMIC_T_FOLLOW_MIN
    self.dynamic_follow_max = DYNAMIC_T_FOLLOW_MAX
    self.dynamic_follow_curve = DYNAMIC_T_FOLLOW_CURVE
    self.park_assist = False
    self.park_distance = STOP_DISTANCE
    self.radar_only_lead = False

    self.v_desired_trajectory = np.zeros(CONTROL_N)
    self.a_desired_trajectory = np.zeros(CONTROL_N)
    self.j_desired_trajectory = np.zeros(CONTROL_N)

  def read_tweaks_params(self):
    if self.param_read_frame % max(1, int(1. / self.dt)) == 0:
      self.launch_assist = self.params.get_bool("LaunchAssist")
      self.launch_eagerness = self.params.get("LaunchEagerness", return_default=True)
      self.dynamic_follow = self.params.get_bool("DynamicFollow")
      self.dynamic_follow_min = self.params.get("DynamicFollowMinTime", return_default=True) / 100.0
      self.dynamic_follow_max = self.params.get("DynamicFollowMaxTime", return_default=True) / 100.0
      self.dynamic_follow_curve = self.params.get("DynamicFollowCurve", return_default=True) / 100.0
      self.park_assist = self.params.get_bool("ParkAssist")
      self.park_distance = self.params.get("ParkDistance", return_default=True) / 100.0
      self.radar_only_lead = self.params.get_bool("RadarOnlyLead")
    self.param_read_frame += 1

  def lead_model(self, sm):
    # Radar-Only Lead Tracking: predict the lead's motion from radar alone, as before the model/radar fusion
    return None if self.radar_only_lead else sm['modelV2']

  def launch_assist_ready(self, sm) -> bool:
    if not self.launch_assist:
      self.launch_state = LAUNCH_READY
      return False

    CS = sm['carState']
    lead = sm['radarState'].leadOne
    stopped = CS.vEgo <= LAUNCH_MAX_EGO_SPEED
    v_thresh = float(np.interp(self.launch_eagerness, LAUNCH_VLEAD_BP, LAUNCH_VLEAD_V))
    lead_departing = lead.present and lead.vLead >= v_thresh

    if self.launch_state == LAUNCH_DONE and stopped and not lead_departing:
      self.launch_state = LAUNCH_READY

    can_fire = (self.launch_state in (LAUNCH_READY, LAUNCH_LAUNCHING) and
                lead.present and stopped and not CS.brakePressed and not CS.gasPressed and
                lead.dRel >= LAUNCH_MIN_DREL and lead_departing)

    if can_fire:
      self.launch_state = LAUNCH_LAUNCHING
      return True

    if self.launch_state == LAUNCH_LAUNCHING:
      self.launch_state = LAUNCH_DONE if not stopped else LAUNCH_READY

    return False

  def update_assist_indicators(self, long_engaged: bool) -> None:
    # Only surface the assists to the UI while they can actually act on the car
    self.launch_assist_indicator = bool(long_engaged and self.launch_assist_active)
    self.halt_assist_indicator = bool(long_engaged and self.mpc.park_assist_active)

  def update(self, sm):
    LongitudinalPlannerSP.update(self, sm)

    v_ego = sm['carState'].vEgo
    personality = sm['selfdriveState'].personality
    v_cruise_kph = min(sm['carState'].vCruise, V_CRUISE_MAX)
    v_cruise = v_cruise_kph * CV.KPH_TO_MS
    a_cruise_min = A_CRUISE_MIN
    if sm['controlsState'].forceDecel:
      v_cruise = 0.0
      a_cruise_min = A_FORCE_DECEL_MIN

    long_control_off = sm['controlsState'].longControlState == LongCtrlState.off

    # Reset current state when not engaged, or user is controlling the speed
    reset_state = long_control_off if self.CP.openpilotLongitudinalControl else not sm['selfdriveState'].enabled
    # PCM cruise speed may be updated a few cycles later, check if initialized
    v_cruise_initialized = sm['carState'].vCruise != V_CRUISE_UNSET
    reset_state = reset_state or not v_cruise_initialized

    if reset_state:
      self.v_desired_filter.x = v_ego
      self.output_a_target = np.clip(sm['carState'].aEgo, ACCEL_MIN, ACCEL_MAX)
      self.a_cruise = self.output_a_target
      self.accel_boost.reset()
      self.curve_speed.reset()

    # Prevent divergence, smooth in current v_ego
    self.v_desired_filter.x = max(0.0, self.v_desired_filter.update(v_ego))

    # No change cost when user is controlling the speed, or when standstill
    prev_accel_constraint = not (reset_state or sm['carState'].standstill)

    # Get new v_cruise and a_target from Smart Cruise Control and Speed Limit Assist
    prev_output_a_target = self.output_a_target  # the cruise law's lower bound, before update_targets reseeds it
    v_cruise, self.output_a_target = LongitudinalPlannerSP.update_targets(self, sm, self.v_desired_filter.x, self.output_a_target, v_cruise)

    self.mpc.set_weights(prev_accel_constraint, personality=personality)
    self.read_tweaks_params()
    tweaks_kwargs = {
      'dynamic_follow': self.dynamic_follow, 't_follow_min': self.dynamic_follow_min,
      't_follow_max': self.dynamic_follow_max, 't_follow_curve': self.dynamic_follow_curve,
      'park_assist': self.park_assist, 'park_distance': self.park_distance, 'park_mode': PARK_MODE_ALL_LOW_SPEED,
    }
    if self.CP.openpilotLongitudinalControl:
      self.mpc.set_cur_state(self.v_desired_filter.x, self.output_a_target)
      self.mpc.update(self.lead_model(sm), sm['radarState'], personality=personality, **tweaks_kwargs)
    else:
      self.mpc.set_cur_state(v_ego, sm['carState'].aEgo)
      self.mpc.update(None, sm['radarState'], personality=personality, **tweaks_kwargs)

    self.v_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC, self.mpc.v_solution)
    self.a_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC, self.mpc.a_solution)
    self.j_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC[:-1], self.mpc.j_solution)

    # TODO counter is only needed because radar is glitchy, remove once radar is gone
    self.fcw = self.mpc.crash_cnt > 2 and not sm['carState'].standstill
    if self.fcw:
      cloudlog.info("FCW triggered")

    # Save starting point for next iteration
    a_prev = self.output_a_target

    action_t =  self.CP.longitudinalActuatorDelay + DT_MDL
    output_a_target_mpc = get_accel_from_plan(self.v_desired_trajectory, self.a_desired_trajectory, CONTROL_N_T_IDX,
                                              action_t=action_t)
    output_should_stop_mpc = should_stop(v_ego, output_a_target_mpc)
    curve_offset = self.curve_speed.update(sm['modelV2'], sm['vehicleParameters'].roll)
    output_a_target_e2e = sm['modelV2'].action.desiredAcceleration + curve_offset
    output_should_stop_e2e = sm['modelV2'].action.shouldStop

    self.a_cruise = get_cruise_accel(v_cruise, self.v_desired_filter.x, self.a_cruise, prev_output_a_target, self.dt, a_cruise_min)
    cruise_should_stop = should_stop(v_ego, self.a_cruise)

    output_a_target_e2e = self.accel_boost.update(sm, output_a_target_e2e, curve_offset)

    candidates = [(output_a_target_mpc, self.mpc.source, output_should_stop_mpc),
                  (self.a_cruise, LongitudinalPlanSource.cruise, cruise_should_stop),
                  (output_a_target_e2e, LongitudinalPlanSource.e2e, output_should_stop_e2e)]

    output_a_target, self.mpc.source, _ = min(candidates, key=lambda c: c[0])
    stop_request = any(should_stop for _, _, should_stop in candidates)

    self.launch_assist_active = self.launch_assist_ready(sm)
    self.launch_assist_latched = self.launch_state == LAUNCH_DONE
    if self.launch_assist_active:
      output_a_target = output_a_target_mpc
      stop_request = output_should_stop_mpc

    if self.mpc.park_assist_active and sm['carState'].vEgo <= LAUNCH_MAX_EGO_SPEED:
      output_a_target = output_a_target_mpc
      stop_request = output_should_stop_mpc

    self.output_should_stop = stop_request
    self.update_assist_indicators(self.CP.openpilotLongitudinalControl and not reset_state)

    self.output_a_target = np.clip(output_a_target, ACCEL_MIN, ACCEL_MAX)

    self.v_desired_filter.x = self.v_desired_filter.x + self.dt * (self.output_a_target + a_prev) / 2.0

  def publish(self, sm, pm):
    plan_send = messaging.new_message('longitudinalPlan')

    plan_send.valid = sm.all_checks()

    longitudinalPlan = plan_send.longitudinalPlan
    longitudinalPlan.modelMonoTime = sm.logMonoTime['modelV2']
    longitudinalPlan.processingDelay = (plan_send.logMonoTime - sm.logMonoTime['modelV2']) / 1e9
    longitudinalPlan.solverExecutionTime = self.mpc.solve_time

    longitudinalPlan.speeds = self.v_desired_trajectory.tolist()
    longitudinalPlan.accels = self.a_desired_trajectory.tolist()
    longitudinalPlan.jerks = self.j_desired_trajectory.tolist()

    longitudinalPlan.hasLead = sm['radarState'].leadOne.present or sm['radarState'].leadTwo.present
    longitudinalPlan.longitudinalPlanSource = self.mpc.source
    longitudinalPlan.fcw = self.fcw

    longitudinalPlan.aTarget = float(self.output_a_target)
    longitudinalPlan.shouldStop = bool(self.output_should_stop)
    longitudinalPlan.allowBrake = True

    pm.send('longitudinalPlan', plan_send)

    self.publish_longitudinal_plan_sp(sm, pm)
