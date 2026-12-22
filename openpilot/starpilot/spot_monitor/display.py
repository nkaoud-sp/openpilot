"""Optional UI-only warnings; never modifies carState or controls inputs."""
from openpilot.starpilot.drive_state.forward import vision_drive_ready
from openpilot.starpilot.spot_monitor.clocks import clock_pair_ns
from openpilot.starpilot.spot_monitor.preferences import read_preferences
from openpilot.starpilot.ui.pip_warning import PiPWarningSource


class VisionASMDisplay:
  def __init__(self):
    self.source = PiPWarningSource()

  def update(self, params, sm) -> tuple[bool, bool]:
    try:
      saved = read_preferences(params)
      pair = clock_pair_ns()
      if pair is None or not saved.readable or not saved.valid or not saved.preferences.enabled:
        self.source.close()
        return False, False
      mono, boot = pair
      return self.source.sample(enabled=vision_drive_ready(sm, mono), settings_fingerprint=saved.fingerprint,
                                now_mono_ns=mono, now_boot_ns=boot)
    except Exception:
      self.source.close()
      return False, False
