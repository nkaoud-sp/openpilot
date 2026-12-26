"""V-ASM test recordings: a manual Record switch, independent of driving, and what it marks on disk.

While KEY is set, all three cameras and the logs are recorded whether or not the car is on, including the cabin camera even
if "Record and Upload Driver Camera" is off. loggerd marks each recorded segment, and the deleter keeps marked ones longest.
The key clears itself when a drive ends and at boot, so one press is one recording.
"""

import os
from pathlib import Path

from openpilot.common.hardware.hw import Paths
from openpilot.system.loggerd.xattr_cache import getxattr

KEY = "VASMRecording"
PROGRESS_KEY = "VASMExportProgress"  # "3 / 30" minutes while shareable copies are being made, otherwise empty.
SEGMENT_ATTR = "user.vasm_recording"  # Set by loggerd.cc on each recorded segment directory.
PARKED_LIMIT_SECONDS = 60 * 60  # A forgotten parked recording would drain the car battery and fill the disk.


def is_recorded(segment: str | os.PathLike) -> bool:
  return getxattr(str(segment), SEGMENT_ATTR) is not None


def exports_root() -> Path:
  """Finished recordings, ready to download. Outside the log folder, so nothing here is ever uploaded."""
  return Path(Paths.log_root().rstrip("/")).parent / "vasm_recordings"


class ParkedLimit:
  """Stops a recording that has run for the limit without the car being on."""

  def __init__(self, limit_seconds: float = PARKED_LIMIT_SECONDS):
    self.limit_seconds = limit_seconds
    self.since: float | None = None

  def expired(self, recording: bool, started: bool, now: float) -> bool:
    if not recording or started:
      self.since = None
      return False
    if self.since is None:
      self.since = now
    return now - self.since >= self.limit_seconds
