"""Times the speed sign reader on the device, standing still and without a camera:

  python -m openpilot.starpilot.sign_reader.bench
"""

import os
import time

import numpy as np

from openpilot.common.realtime import set_core_affinity
from openpilot.starpilot.sign_reader.network import FRAME_SIZE, STRIP, SignNetworks, crop_strip, cut, lift, prepare_strip
from openpilot.starpilot.sign_reader.runtime import INTERVAL_SECONDS
from openpilot.starpilot.vision_cpu import LITTLE_CORES

LOOKS = 100


def main() -> None:
  set_core_affinity(list(LITTLE_CORES))
  width, height = FRAME_SIZE
  rng = np.random.default_rng(0)
  y, uv = rng.integers(0, 256, (height, width), np.uint8), rng.integers(100, 156, (height // 2, width), np.uint8)
  networks, took = SignNetworks(), {"picture": [], "search": [], "read one sign": []}
  for _ in range(LOOKS):
    started = time.perf_counter()
    picture = lift(prepare_strip(crop_strip(y, uv)))
    prepared = time.perf_counter()
    networks.finder(picture)
    searched = time.perf_counter()
    for _zoom in range(3):
      networks.reader(cut(picture, 320.0, 70.0, 18.0))
    for name, seconds in zip(took, (prepared - started, searched - prepared, time.perf_counter() - searched), strict=True):
      took[name].append(1000 * seconds)
  print(f"{LOOKS} looks at {STRIP} on cores {sorted(os.sched_getaffinity(0))}, milliseconds (middle, slowest):")
  for name, values in took.items():
    print(f"  {name:14}{np.median(values):7.1f}{max(values):7.1f}")
  look = np.median(took["picture"]) + np.median(took["search"])
  print(f"One little core is busy {100 * look / max(1000 * INTERVAL_SECONDS, 4 * look):.0f}% of the time, without a sign in view.")


if __name__ == "__main__":
  main()
