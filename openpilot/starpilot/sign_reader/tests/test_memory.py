import math

import numpy as np
import pytest

from openpilot.starpilot.sign_reader.memory import ACCURATE, METERS_PER_DEGREE, Position, RoadMemory

SPEED, STEP = 20.0, 0.25
LATITUDE, LONGITUDE = 40.0, -0.0005  # Across the first meridian, where cells turn negative.


def at(north, east, degrees, accuracy=4.0):
  return Position(LATITUDE + north / METERS_PER_DEGREE, LONGITUDE + east / METERS_PER_DEGREE / math.cos(math.radians(LATITUDE)),
                  math.radians(degrees % 360), accuracy)


class Drives:
  """Each call is a drive north on a road at `east`; `signs` are (meters along the road, limit) as read then."""
  def __init__(self, path):
    self.path, self.now = path, 0.0

  def __call__(self, signs=(), start=0.0, end=2000.0, east=0.0, degrees=0.0, noise=0.0, accuracy=4.0):
    memory, limit, meters, shown = RoadMemory(self.path), 0, 0.0, {}
    rng = np.random.default_rng(0)
    for i in range(int((end - start) / (SPEED * STEP))):
      along = start + i * SPEED * STEP
      for place, number in signs:
        if along - SPEED * STEP < place <= along:
          limit, meters = number, 0.0
      off = rng.normal(0, noise, 2) if noise else (0, 0)
      a = math.radians(degrees)
      position = at(along * math.cos(a) + off[0], east + along * math.sin(a) + off[1], degrees, accuracy)
      shown[along] = memory.update(self.now, position, SPEED, limit, meters)
      self.now += STEP
      meters += SPEED * STEP
    memory.save(self.now)
    return shown


@pytest.fixture
def drive(tmp_path):
  return Drives(tmp_path / "roads.jsonl")


def test_a_limit_is_shown_at_once_the_next_time_and_only_where_it_applied(drive):
  assert drive([(500, 80)])[1000] == (80, False)
  shown = drive(noise=3.0)
  assert shown[400] == (0, False) and shown[600] == (80, True) == shown[1995]
  assert drive(start=1200)[1250] == (80, True)  # Joining the road behind the sign.
  assert drive(end=2500)[2400] == (0, False)


def test_other_directions_and_roads_do_not_count(drive):
  drive([(0, 80)])
  memory = RoadMemory(drive.path)
  for degrees, east, step in ((180, 0, (-5, 0)), (90, -400, (0, 5)), (0, 30, (5, 0))):  # Opposite, crossing, next to it.
    limits = {memory.update(i * STEP, at(1000 + i * step[0], east + i * step[1], degrees), SPEED, 0, 0.0)[0] for i in range(150)}
    assert limits == {0}


def test_turning_off_forgets_it_and_a_short_gap_does_not(drive):
  drive([(0, 80)])
  memory = RoadMemory(drive.path)
  for i in range(40):
    shown = memory.update(i * STEP, at(500 + 5 * i, 0, 0), SPEED, 0, 0.0)
  assert shown == (80, True)
  for i in range(40, 60):
    assert memory.update(i * STEP, None, SPEED, 0, 0.0) == (80, True)
  assert memory.update(15.0, at(800, 60, 90), SPEED, 0, 0.0) == (0, False)


def test_a_sign_read_now_comes_first_unless_the_remembered_one_was_nearer(drive):
  drive([(0, 80), (1000, 50)])
  shown = drive([(0, 80)])  # The second sign is missed this time.
  assert shown[900] == (80, False) and shown[1300] == (50, True)
  assert drive()[1500] == (50, True)  # And that did not change what is saved.
  assert drive([(1000, 60)])[1010] == (60, False)
  assert drive()[1500] == (60, True)


def test_a_missed_sign_is_corrected_by_one_drive_and_agreement_survives_a_wrong_one(drive):
  drive([(0, 80)])  # The 50 at 1000 is missed.
  drive([(1000, 50)])
  assert drive()[1500] == (50, True)
  for _ in range(3):
    drive([(1000, 50)])
  drive([(1000, 90)])
  assert drive()[1500] == (50, True)
  for _ in range(3):
    drive([(1000, 90)])
  assert drive()[1500] == (90, True)


def test_a_poor_position_neither_teaches_nor_shows(drive):
  drive([(0, 80)], accuracy=ACCURATE + 1)
  assert not drive.path.exists()
  drive([(0, 80)])
  assert set(drive(accuracy=ACCURATE + 1).values()) == {(0, False)}


def test_a_broken_file_loses_only_the_broken_lines_and_stays_small(drive):
  drive([(0, 80)])
  with drive.path.open("ab") as file:
    file.write(b"[1,2\nnull\n[91,0,0,80,0,1]\n[1,1,NaN,80,0,1]\n\xff\xfe[40.0,")
  assert drive([(3000, 60)], start=2900, end=3400)[3100] == (60, False)
  assert drive()[1000] == (80, True) and drive(start=2950, end=3400)[3200] == (60, True)
  count = RoadMemory(drive.path).count
  line = drive.path.read_text(errors="replace").splitlines()[-1]
  with drive.path.open("a") as file:
    file.write((line + "\n") * 3000)
  assert RoadMemory(drive.path).count == count == len(drive.path.read_text().splitlines())


def test_forget_legacy_samples_preserves_other_signs_with_same_number(drive):
  drive([(0, 80), (1000, 80)])
  drive([(0, 80)], east=50)
  memory = RoadMemory(drive.path)
  for i in range(20):
    assert memory.update(i * STEP, at(500 + i * 5, 0, 0), SPEED, 0, 0)
  memory.forget(80, "")
  assert drive()[600] == (0, False)
  assert drive()[1500] == (80, True)
  assert drive(east=50)[600] == (80, True)
