# Vision-ASM port for comma 3X

Source: [StarPilot stable b30674c9d9f14757ab8899d3749056b8e16559b5](https://github.com/StarPilotHQ/StarPilot/tree/b30674c9d9f14757ab8899d3749056b8e16559b5).
Target: `nkaoud-sp/openpilot`, `dev-sp-opv1.0-v0.2_vasm__2`, starting at `62cc1bf57`.
The upstream MIT license is preserved in `LICENSE`. Model and SNPE runtime assets
are copied byte-for-byte from that revision; `runtime.json` and the inference
module retain their integrity checks.

## Setup

On comma 3X, while the vehicle is off, open **Settings → Visuals → Vision-ASM → SETUP**.
The setup screen uses the existing driver-camera preview request. It restores
the previous preview setting when closed and closes automatically onroad.

Select **Left window** or **Right window** and tap at least three points around
the window visible on that side of the mirrored preview. Either or both sides
can be configured. Use **Undo**, **Clear side**, or **Clear both** to correct
the outline. Crossed polygons and incomplete outlines cannot be saved.
Camera sides are converted to display sides explicitly; the preview's left
window supplies the left warning.

First-time setup now starts with editable window outlines traced from the owner's
raw 1928×1208 `driver.jpg`. Camera-left covers the garage-wall window and
camera-right covers the white-car window. The mirrored editor reverses these
display positions automatically. The photograph itself is not committed.
These outlines are specific to that vehicle and mount: inspect them on the live
preview before enabling and saving. Existing saved or cleared regions are never
replaced, and opening setup does not save settings or start inference.
Use **Load preset** to load these regions into an existing setup draft. This
resets the draft to disabled and does not change saved settings until **Save**.

Set **Enabled: On**, then **Save**. Enable **Show Blind Spot Warnings** in Visuals
to show warnings. **Close** discards unsaved changes. Confidence defaults to
0.85 and confirmation to 0.30 seconds; their buttons cycle the allowed settings.
To disable inference, set **Enabled: Off** and save. **Clear both** also disables
the draft and removes its regions when saved.

## Integration

- The manager runs `vasmd` only on comma 3X (`tizi`), onroad, with enabled valid
  preferences and a model file. DSP failures and stale inputs produce no warnings.
- `spotMonitorState` uses the formerly empty Event slot **137**, retaining that
  slot's schema ID. Existing `gpsLocationSP` at **136** is unchanged. This port's
  wire slot differs from StarPilot's; StarPilot logs must not be replayed as
  this fork's schema without an explicit conversion.
- The inference service, geometry, temporal policy, source timestamps, expiry,
  model checks and DSP worker come from upstream. CPU placement uses cores 0–2;
  this branch does not include StarPilot's sign-inference processes.
- The native sunnypilot setup screen replaces StarPilot's Galaxy settings editor.
  `VASMPreferences` is a persistent byte document, defaulting to disabled when
  absent. It is not restored through generic settings backups because polygons
  depend on the device mounting and vehicle.
- Both sunnypilot HUD layouts combine the visual warning with OEM BSM only at
  rendering time. No vehicle state, lane-change logic, steering, braking or
  driver-monitoring behavior is changed.
- SCons builds the native crop-preparation library on AGNOS. The model and ARM64
  worker/runtime are bundled under `openpilot/starpilot/assets/vision_models/vasm`.
  The DSP runner must remain executable in Git. Rebuilding it requires SNPE
  1.61 headers supplied with `--headers`; this fork does not contain the upstream
  pinned header commit.

## Validation boundaries

Local validation: **87 tests passed** on Linux using this branch's checked-out
opendbc and locally compiled msgq and parameter bindings. The setup screen imports
with the pinned Raylib package, and its preview lifecycle and save guards are
tested. The native image-preparation implementation is compiled and compared
against OpenCV in the inference tests.

Host tests cover crop parity against OpenCV, pinned asset identities, DSP worker
timeouts/errors, settings validation, forward-gear gating, stale frames, clock
discontinuities, warning expiry, mirrored editor coordinates and schema isolation.
They do not establish real-world detection accuracy or on-device timing.

Before road use, verify the full AGNOS build on comma 3X, both polygon mappings
while parked, process startup/shutdown, driver-camera coexistence, inference
latency and CPU/thermal load. The warning is an experimental visual aid and does
not establish that an adjacent lane is clear.
