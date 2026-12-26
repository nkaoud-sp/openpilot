"""Side windows the car detector looks at, shared by recording export, training and evaluation.

Coordinates are pixels in a 1928x1208 frame. Every window has the detector's 320:256 aspect ratio.
Sides are camera sides: the cabin camera faces backwards, so its camera-left is the car's right.
"""

FRAME_SIZE = (1928, 1208)
INPUT_SIZE = (320, 256)  # Width, height; both multiples of 64, the detector's coarsest stride.

# (camera, side) -> x0, y0, x1, y1
WINDOWS = {
  ("cabin", "left"): (90, 250, 730, 762),
  ("cabin", "right"): (1198, 250, 1838, 762),
  ("wide", "left"): (0, 290, 960, 1058),
  ("wide", "right"): (968, 290, 1928, 1058),
}


def crop(image, camera: str, side: str):
  if (image.shape[1], image.shape[0]) != FRAME_SIZE:
    raise ValueError(f"Expected a {FRAME_SIZE[0]}x{FRAME_SIZE[1]} frame, got {image.shape[1]}x{image.shape[0]}")
  x0, y0, x1, y1 = WINDOWS[camera, side]
  return image[y0:y1, x0:x1]


# The other sensor sold in these devices, with 3/4 of the pixels per degree around the same centre.
OS_FRAME_SIZE = (1344, 760)
OS_SCALE = 0.75


def windows_for(size: tuple[int, int]) -> dict[tuple[str, str], tuple[int, int, int, int]]:
  """The same views in a frame of this size. A window that would leave the frame is shifted back in, keeping its shape."""
  if size == FRAME_SIZE:
    return WINDOWS
  if size != OS_FRAME_SIZE:
    raise ValueError(f"no side windows for {size[0]}x{size[1]} video")
  result = {}
  for key, box in WINDOWS.items():
    spans = []
    for axis in (0, 1):
      length = round((box[axis + 2] - box[axis]) * OS_SCALE / 2) * 2
      start = round(((box[axis] - FRAME_SIZE[axis] / 2) * OS_SCALE + size[axis] / 2) / 2) * 2
      spans.append((min(max(start, 0), size[axis] - length), length))
    (x, w), (y, h) = spans
    result[key] = (x, y, x + w, y + h)
  return result
