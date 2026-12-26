"""Side windows the car detector looks at, shared by training and evaluation.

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
