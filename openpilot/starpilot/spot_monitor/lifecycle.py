"""Manager eligibility for the comma 3X Vision-ASM port."""
import os


def supported_hardware() -> bool:
  from openpilot.common.hardware import HARDWARE, COMMA_HARDWARE
  return COMMA_HARDWARE and HARDWARE.get_device_type() == "tizi"


def vasm_monitor(started, params, CP) -> bool:
  if not started or not supported_hardware():
    return False
  from openpilot.starpilot.spot_monitor.preferences import enabled
  if not enabled(params, development=True):
    return False
  from openpilot.starpilot.spot_monitor.inference import DEFAULT_MODEL_PATH
  path = os.getenv("STARPILOT_VASM_MODEL_PATH", str(DEFAULT_MODEL_PATH))
  return bool(path) and os.path.isabs(path) and os.path.isfile(path)
