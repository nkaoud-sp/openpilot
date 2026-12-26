import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("onnxruntime")

from openpilot.starpilot.spot_monitor.side_windows import FRAME_SIZE, INPUT_SIZE, WINDOWS, crop
from openpilot.tools.vasm_detector.detector import BINS, decode
from openpilot.tools.vasm_detector.evaluate import average_precision, match, score
from openpilot.tools.vasm_detector.prepare import label

CAR, PERSON = 2, 0


def scene(*blobs):
  mask = np.zeros(INPUT_SIZE[::-1], np.uint8)
  for x0, y0, x1, y1 in blobs:
    mask[y0:y1, x0:x1] = 1
  return np.zeros((*INPUT_SIZE[::-1], 3), np.uint8), mask


def teacher(*found):
  return lambda image: [(c, s, np.array(b, float)) for c, s, b in found]


def test_windows_fit_the_frame_and_keep_the_input_shape():
  frame = np.zeros((FRAME_SIZE[1], FRAME_SIZE[0], 3), np.uint8)
  for (camera, side), (x0, y0, x1, y1) in WINDOWS.items():
    assert 0 <= x0 < x1 <= FRAME_SIZE[0] and 0 <= y0 < y1 <= FRAME_SIZE[1]
    assert (x1 - x0) * INPUT_SIZE[1] == (y1 - y0) * INPUT_SIZE[0]
    assert crop(frame, camera, side).shape == (y1 - y0, x1 - x0, 3)
  with pytest.raises(ValueError):
    crop(frame[:-1], "cabin", "left")


def test_touching_cars_are_split_by_the_teacher():
  image, mask = scene((50, 50, 250, 100))
  boxes, ignore = label(image, mask, teacher((CAR, .9, (50, 50, 150, 100)), (CAR, .8, (150, 50, 250, 100))))
  assert sorted(boxes) == [[50, 50, 150, 100], [150, 50, 250, 100]] and ignore == []


def test_box_is_tightened_to_the_human_mask():
  image, mask = scene((60, 60, 140, 100))
  assert label(image, mask, teacher((CAR, .9, (50, 50, 150, 105))))[0] == [[60, 60, 140, 100]]


def test_teacher_car_without_mask_is_dropped():
  image, mask = scene((10, 10, 40, 40))
  assert label(image, mask, teacher((CAR, .9, (200, 100, 300, 200)), (PERSON, .9, (10, 10, 40, 40)))) == ([], [])


def test_small_or_narrow_unnamed_blob_is_ignored_not_background():
  image, mask = scene((10, 10, 40, 30), (100, 10, 150, 110))
  assert label(image, mask, teacher()) == ([], [[10, 10, 40, 30], [100, 10, 150, 110]])


def test_large_unnamed_blob_is_a_close_vehicle():
  image, mask = scene((10, 10, 110, 90))
  assert label(image, mask, teacher()) == ([[10, 10, 110, 90]], [])


def test_our_own_driver_does_not_hide_the_car_behind_them():
  image, mask = scene((100, 100, 200, 160))
  assert label(image, mask, teacher((PERSON, .9, (50, 0, 210, 256))))[0] == [[100, 100, 200, 160]]


def test_same_vehicle_named_twice_counts_once():
  image, mask = scene((50, 50, 150, 100))
  assert len(label(image, mask, teacher((CAR, .9, (50, 50, 150, 100)), (7, .6, (52, 50, 150, 100))))[0]) == 1


def test_decode_places_a_box():
  w, h = INPUT_SIZE
  cells = sum((w // s) * (h // s) for s in (8, 16, 32, 64))
  output = np.zeros((cells, 1 + 4 * BINS), np.float32)
  index = 10 * (w // 8) + 12  # Stride 8, column 12, row 10: centre (96, 80).
  output[index, 0] = .9
  output[index, 1:] = np.where(np.tile(np.arange(BINS), 4) == 2, 50, 0)  # Every edge two strides away.
  boxes, scores = decode(output, (0,), INPUT_SIZE, .5)
  np.testing.assert_allclose(boxes, [[80, 64, 112, 96]], atol=1e-3)
  np.testing.assert_allclose(scores, [.9])
  assert len(decode(output, (0,), INPUT_SIZE, .95)[0]) == 0


def test_match_finds_each_vehicle_once_and_skips_ignored():
  truth, ignore = [[0, 0, 100, 100]], [[200, 200, 260, 250]]
  assert match(np.array([[0, 0, 100, 100], [0, 0, 98, 100], [205, 205, 250, 245]], float), truth, ignore) == [True, False, None]


def test_average_precision():
  assert average_precision([.9, .8], [True, True], 2) == 1
  assert average_precision([.9, .8], [False, True], 1) == .5
  assert average_precision([], [], 3) == 0


def test_score_catches_occupied_window_at_the_false_alarm_limit():
  car = [10, 10, 110, 90]
  records = [{"boxes": [car], "ignore": []}] + [{"boxes": [], "ignore": []}] * 20
  box = np.array([car], float)
  result = score(records, [(box, np.array([.6]))] + [(box, np.array([.3]))] * 20)
  assert result["caught"] == 1 and result["threshold"] == .3 and result["occupied"] == 1 and result["empty"] == 20
  assert score(records, [(box, np.array([.2]))] + [(box, np.array([.3]))] * 20)["caught"] == 0
