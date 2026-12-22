import numpy as np
import pytest

from openpilot.starpilot.spot_monitor.dsp import NORMALIZE
from openpilot.starpilot.spot_monitor.policy import crop_for_side, polygon_pixels
from openpilot.starpilot.spot_monitor.preferences import default_annotation
from openpilot.starpilot.spot_monitor.raster import fill_polygon, normalize

cv2 = pytest.importorskip("cv2", reason="cv2 is only the reference here, not a device dependency")


def test_normalize_matches_opencv_lookup_exactly():
  image = np.random.default_rng(0).integers(0, 256, (128, 192, 3), dtype=np.uint8)
  reference = cv2.LUT(image, NORMALIZE, dst=np.empty((128, 192, 3), np.float32))
  assert np.array_equal(normalize(image, NORMALIZE, np.empty((128, 192, 3), np.float32)), reference)


def test_square_fill_covers_interior_and_edges_like_opencv():
  pts = np.array([[2, 2], [12, 2], [12, 9], [2, 9]], np.int32)
  reference = np.zeros((12, 15), np.uint8)
  cv2.fillPoly(reference, [pts], 255)
  mask = np.zeros((12, 15), np.uint8)
  fill_polygon(mask, pts)
  assert np.array_equal(mask, reference)


def test_default_regions_mask_differs_from_opencv_only_on_a_few_edge_pixels():
  annotation = default_annotation()
  for side in ("left", "right"):
    crop_for_side(annotation, side, 1928, 1208)
    points = np.asarray(polygon_pixels(annotation, side, 1928, 1208), np.int32)
    left, top = (int(v) for v in points.min(axis=0))
    right, bottom = (int(v) + 1 for v in points.max(axis=0))
    shape = (bottom - top, right - left)
    local = points - (left, top)
    reference = np.zeros(shape, np.uint8)
    cv2.fillPoly(reference, [local], 255)
    mask = np.zeros(shape, np.uint8)
    fill_polygon(mask, local)
    differing = int(np.count_nonzero(mask != reference))
    assert differing <= 0.001 * reference.size, (side, differing, reference.size)


def test_interpolation_codes_match_opencv():
  from openpilot.starpilot.spot_monitor import inference
  assert inference.INTER_LINEAR == cv2.INTER_LINEAR
  assert inference.INTER_AREA == cv2.INTER_AREA
