# Ported from StarPilot: Visual Adjacent-Spot (V-ASM)

Source: https://github.com/StarPilotHQ/StarPilot at commit `b30674c9d9f14757ab8899d3749056b8e16559b5`.
StarPilot is MIT-licensed (Copyright (c) 2018, Comma.ai, Inc., and StarPilot contributors; see its LICENSE and CREDITS.md).

Copied from StarPilot, with changes listed below:

- `openpilot/starpilot/spot_monitor/` (inference, DSP worker, policy, preferences, observation, runtime, tests, native prep).
- `openpilot/starpilot/{saved_source,saved_document,vision_cpu}.py`, `openpilot/starpilot/drive_state/forward.py`.
- `openpilot/starpilot/ui/{vasm_owner,feature_settings_state}.py`.
- `starpilot/assets/vision_models/vasm/` (model, runtime manifest, SNPE/Hexagon runtime libraries).

Changes made for this branch:

- `spot_monitor/clock.py` replaces StarPilot's `speed_limits.vision.observation.clock_pair_ns`; only the pair-clock helper was needed.
- `DEVICE_TTL_NS` is inlined in `drive_state/forward.py` instead of importing `parked_evidence`.
- `VASMRuntime` always uses the solo little-core set. StarPilot's vision-core arbitration (`feature_runtime`) does not exist on this branch.
- Schema: `SpotMonitorState` is added to `cereal/custom.capnp` with a new struct ID, and it is placed at `Event` slot `@137` (formerly the empty `customReserved11`). StarPilot uses `@136` for this message, which is `gpsLocationSP` here. Logs recorded by StarPilot therefore do not decode `spotMonitorState` on this branch.
- Manager: `vasm_monitor` process in `system/manager/process_config.py`, gated on onroad state, an enabled valid `VASMPreferences`, the model asset, and V-Tracker (the `v_tracker` process) being off.
- Settings: V-ASM toggle in the sunnypilot Visuals panel, routed through `VASMOwner`.
- Onroad: `selfdrive/ui/sunnypilot/onroad/vasm_indicators.py`, drawn from the TICI HUD renderer. It reuses the blind-spot icon.
- Default regions: `spot_monitor/default_regions.json` holds camera regions traced from one cabin photo. They apply when no `VASMPreferences` document is saved. Warnings stay off until the user enables them, and saving any settings replaces the defaults.
- `.gitignore`: re-includes the V-ASM runtime `.so` files, which the repo's `*.so` rule would otherwise exclude.

Not ported: StarPilot's Galaxy web editor (`galaxy/web/js/vasm.js`), which is the only place to draw camera regions. The toggle stays unavailable until regions are configured.

## Combined UI (merged from `dev-sp-opv1.0-v0.2d_v-asm`)

- Setup screen (`selfdrive/ui/sunnypilot/layouts/settings/vision_asm.py`) and its entry in Visuals (comma 3X only): ported to this branch's saved-settings format. Saves go through `spot_monitor.actions.commit`, and "Load preset" uses the vehicle defaults in `default_regions.json`.
- `spot_monitor/editor.py`: the annotation draft used by the setup screen, taken unchanged from the other branch.
- Warnings reach the existing blind-spot indicator through `ui_state.vision_asm_left/right` (computed by `selfdrive/ui/sunnypilot/vasm_state.py`). The car's BSM shows amber; V-ASM shows blue. If both fire on one side, the car's amber icon wins.
- The turn-signal flash also reacts to V-ASM warnings, as on the other branch. Its color is not changed.
- Not taken from the other branch: its `display.py`, `clocks.py`, `lifecycle.py`, and inline `default_regions.py`. This branch keeps its own reader, its JSON default regions, and the `vasm_monitor` process.
- The onroad overlay now draws only the confidence labels and status lines. Icons come from the blind-spot indicator.
