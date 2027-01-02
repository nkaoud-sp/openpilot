from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.starpilot.sign_reader import network
from openpilot.starpilot.sign_reader.limit import KEPT_METERS, SpeedLimit
from openpilot.starpilot.sign_reader.memory import METERS_PER_DEGREE, RoadMemory
from openpilot.starpilot.sign_reader.network import (READ_SIZE, STRIP, STRIP_FOCAL, STRIP_SIZE, Sighting, SignNetworks, SmallNet, crop_strip, cut,
                                                      lift, straight_ahead, strip_for)
from openpilot.starpilot.sign_reader.runtime import INTERVAL_SECONDS, SignReader

SOURCE = Path(network.__file__).with_name("small_net.cc")


@pytest.fixture(scope="module")
def library(tmp_path_factory):
  compiler = shutil.which("g++") or shutil.which("clang++")
  if compiler is None:
    pytest.skip("no compiler")
  out = tmp_path_factory.mktemp("net") / "libsmall_net.so"
  subprocess.run([compiler, "-O2", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror", "-o", str(out), str(SOURCE)], check=True)
  return out


def slow_net(layers, weights, picture):
  """The same sums, written plainly."""
  now, at = picture.astype(np.float64) / 255, 0
  for kind, n_in, n_out, k, stride, relu in layers:
    bias, at = weights[at:at + n_out], at + n_out
    if kind == 2:
      now = bias + now.ravel() @ weights[at:at + n_in * n_out].reshape(n_in, n_out)
      at += n_in * n_out
    else:
      size = k * k * n_out * (1 if kind == 1 else n_in)
      taps, at = weights[at:at + size].reshape(k, k, -1, n_out), at + size
      wide = np.pad(now, ((k // 2, k // 2), (k // 2, k // 2), (0, 0)))
      rows, columns = (range(0, n, stride) for n in now.shape[:2])
      now = np.array([[bias + (np.einsum("yxi,yxi->i", wide[r:r + k, c:c + k], taps[:, :, 0]) if kind == 1 else
                               np.einsum("yxi,yxio->o", wide[r:r + k, c:c + k], taps)) for c in columns] for r in rows])
    now = np.maximum(now, 0) if relu else now
  return now.ravel()


def test_the_engine_does_the_sums(library):
  layers = np.array([(0, 3, 5, 3, 2, 1), (1, 5, 5, 3, 1, 1), (0, 5, 4, 1, 1, 0), (1, 4, 4, 3, 2, 1), (2, 48, 3, 1, 1, 0)], np.int32)
  rng = np.random.default_rng(0)
  weights = rng.normal(0, 0.5, 5 + 135 + 5 + 45 + 4 + 20 + 4 + 36 + 3 + 144).astype(np.float32)
  picture = rng.integers(0, 256, (13, 11, 3), np.uint8)
  assert SmallNet(layers, weights, library)(picture) == pytest.approx(slow_net(layers, weights, picture), abs=1e-4)
  with pytest.raises(RuntimeError):
    SmallNet(layers, weights[:-1], library)(picture)


@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("n", [1, 3, 6, 8, 13])
@pytest.mark.parametrize("columns", [1, 2, 6, 9])
def test_the_blocks_leave_nothing_out(library, stride, n, columns):
  """The fast loops take 8, 4 and 1 numbers and 4 and 1 places at a time."""
  layers = np.array([(0, 3, n, 3, stride, 1), (1, n, n, 3, stride, 0), (0, n, n + 1, 1, stride, 0), (0, n + 1, 2, 3, 1, 0)], np.int32)
  rng = np.random.default_rng(columns)
  weights = rng.normal(0, 0.5, n + 27 * n + n + 9 * n + (n + 1) * (n + 1) + 2 + 18 * (n + 1)).astype(np.float32)
  picture = rng.integers(0, 256, (5, columns, 3), np.uint8)
  assert SmallNet(layers, weights, library)(picture) == pytest.approx(slow_net(layers, weights, picture), abs=1e-3)


def test_the_device_library_is_for_the_device_and_has_the_functions():
  raw = network.LIBRARY.read_bytes()
  assert raw[:5] == b"\x7fELF\x02" and int.from_bytes(raw[18:20], "little") == 183  # 64-bit ARM.
  assert b"small_net_run" in raw and b"small_net_abi" in raw


def test_the_strip_is_the_same_view_on_both_sensors():
  assert strip_for(1928, 1208) == STRIP
  x0, y0, x1, y1 = strip_for(1344, 760)
  assert (x1 - x0, y1 - y0) == (720, 162) and all(v % 2 == 0 for v in (x0, y0, x1, y1))
  with pytest.raises(ValueError):
    strip_for(640, 480)
  y, uv = np.arange(1208)[:, None] % 256 * np.ones((1, 1928)), np.arange(604)[:, None] % 256 * np.ones((1, 1928))
  strip = crop_strip(y.astype(np.uint8), uv.astype(np.uint8))
  assert strip.shape == (324, 960) and strip[0, 0] == 434 % 256 and strip[216, 0] == 217


def test_dark_pictures_are_lifted():
  assert lift(np.full((4, 4, 3), 25, np.uint8)).max() == 79 and lift(np.full((4, 4, 3), 90, np.uint8)).max() == 90


def test_cutting_keeps_the_middle_and_repeats_the_edges():
  ramp = np.repeat(np.arange(200, dtype=np.uint8)[None, :, None], 60, 0).repeat(3, 2)
  for half in (8.0, 16.0, 40.0):
    piece = cut(ramp, 100.0, 30.0, half)
    assert piece.shape == (READ_SIZE, READ_SIZE, 3) and abs(piece[:, READ_SIZE // 2 - 1:READ_SIZE // 2 + 1].mean() - 99.5) < 1
    assert piece[0, -1, 0] - piece[0, 0, 0] == pytest.approx(2 * half * (1 - 1 / READ_SIZE), abs=1.5)
  assert cut(ramp, 0.0, 0.0, 16.0)[0, 0, 0] == 0


def test_signs_are_found_up_to_the_edges_of_the_strip():
  for r, c in ((0, 0), (17, 79), (17, 0), (0, 79), (9, 40)):
    out = np.zeros((18, 80, 2), np.float32)
    out[..., 0] = -9
    out[r, c] = 3, np.log(2)
    networks = SignNetworks.__new__(SignNetworks)
    networks.finder = lambda _picture, out=out: out.ravel()
    [(score, x, y, height)] = networks.find(None)
    assert score == pytest.approx(0.953, abs=1e-3) and height == pytest.approx(48)
    assert (x, y) == pytest.approx((c * 8 + 4, r * 8 + 4), abs=0.1)


def seen(limit, x=100.0, sure=0.99, size=25.0, y=60.0):
  return Sighting(limit, sure, x, y, size)


def read(*looks, speed=20.0, yaw_rate=0.0, step=0.25):
  limit = SpeedLimit()
  return [limit.update(i * step, list(look), speed, yaw_rate) for i, look in enumerate(looks)], limit


def test_a_number_read_twice_is_the_limit_until_another_is():
  limits, _ = read([seen(80)], [seen(80, 90)], [], [], [], [], [], [seen(50)], [seen(50, 85)], [])
  assert limits == [0, 80, 80, 80, 80, 80, 80, 80, 50, 50]


def test_one_reading_or_doubtful_or_changing_ones_do_not_count():
  assert set(read([seen(110)], [], [])[0]) == {0}
  assert set(read(*[[seen(110, sure=0.25)]] * 8)[0]) == {0}
  assert set(read(*[[seen(110, sure=0.85)]] * 8)[0]) == {0}
  assert read(*[[seen(110, sure=sure)] for sure in (0.4, 0.4, 0.95)])[0] == [0, 0, 110]
  assert set(read([seen(30)], [seen(80)], [seen(50)], [seen(90)])[0]) == {0}


def test_a_wrong_reading_is_outvoted():
  assert read([seen(60)], [seen(80)], [seen(80)], [seen(80)])[0] == [0, 0, 0, 80]


def test_signs_only_move_outward():
  for x, y, same in ((200, 60, True), (100, 40, True), (290, 60, False), (500, 60, False), (240, 120, False)):
    assert read([seen(80, 240)], [seen(80, x, y=y)])[0] == [0, 80 if same else 0], (x, y)
  assert read([seen(80, 400)], [seen(80, 500)])[0] == [0, 80] and read([seen(80, 400)], [seen(80, 340)])[0] == [0, 0]


def test_a_second_sign_beside_or_below_is_kept_apart():
  assert read([seen(30), seen(50, y=95)], [seen(30, 80), seen(50, 80, y=95)])[0][-1] in (30, 50)


def test_a_limit_is_forgotten_far_away_and_after_a_turn():
  _, limit = read([seen(80)], [seen(80)])
  far = [limit.update(1 + i, [], 30.0, 0.0) for i in range(int(KEPT_METERS / 30) + 3)]
  assert far[-5] == 80 and far[-1] == 0
  assert read([seen(80)], [seen(80)], *[[]] * 20, yaw_rate=np.radians(8.0))[0][-1] == 80  # A bend, 40 degrees.
  assert read([seen(80)], [seen(80)], *[[]] * 20, yaw_rate=np.radians(25.0))[0][-1] == 0


class Messages(dict):
  def __init__(self, **messages):
    super().__init__(messages)
    self.valid = dict.fromkeys(messages, True)
    self.alive = dict.fromkeys(messages, True)
    self.seen = dict.fromkeys(messages, True)
    self.updated = dict.fromkeys(messages, False)

  def update(self, _):
    pass


class Memory(SimpleNamespace):
  """Ignores nothing."""
  here = ignored = SimpleNamespace(limit=0, meters=0.0)

  def ignores(self, *_):
    return False


def reader(speed=20.0, look_seconds=0.0, networks=None, yaw_rate=0.0, memory=None, place=None, pitch=None):
  time = [100.0]
  y = np.zeros((1208, 1928), np.uint8)
  client = SimpleNamespace(width=1928, height=1208, stride=1928, uv_offset=1928 * 1208, frame_id=0, timestamp_eof=1, is_connected=lambda: True)

  def recv(_):
    client.frame_id += 1
    return SimpleNamespace(data=np.vstack((y, y[:604])).tobytes())
  client.recv = recv
  sent = []

  def look(_picture):
    time[0] += look_seconds
    return networks(len(sent)) if networks else [seen(80)]
  messages = Messages(carState=SimpleNamespace(vEgo=speed),
                      deviceMotion=SimpleNamespace(angularVelocityDevice=SimpleNamespace(z=yaw_rate, valid=True)),
                      gpsLocationSP=place,
                      extrinsicsCalibration=SimpleNamespace(calStatus="uncalibrated" if pitch is None else "calibrated", rpyCalib=[0.0, pitch or 0.0, 0.0]),
                      speedSignTouch=None)
  made = SignReader(messages, lambda: client, lambda *state: sent.append((time[0], *state)), networks_factory=lambda: look,
                    prepare=lambda strip: np.zeros((*STRIP_SIZE[::-1], 3), np.uint8), clock=lambda: time[0], memory=memory)
  return made, time, sent


def run(networks, seconds, look_seconds=0.0):
  made, time, sent = reader(look_seconds=look_seconds, networks=networks)
  while time[0] < 100 + seconds:
    made.tick()
    time[0] += 0.02
  return sent, np.diff([state[0] for state in sent])


def test_the_loop_looks_more_often_while_something_may_be_a_sign():
  sent, apart = run(lambda _: [], 3)
  assert 0.15 <= apart.min() and apart.max() < 0.19
  sent, apart = run(lambda _: [seen(80)], 3)
  assert 0.1 <= apart.min() and apart.max() < 0.13 and [state[1] for state in sent[:3]] == [0, 80, 80]
  assert run(lambda _: [seen(80, sure=0.02)], 3)[1].min() >= 0.15  # Turned down by the reader.
  apart = run(lambda look: [seen(80)] if look == 5 else [], 3)[1]
  assert apart[4] > 0.14 and apart[5:9].max() < 0.13 and apart[13:].min() > 0.14


def test_slow_looks_come_further_apart():
  assert run(lambda _: [], 10, look_seconds=0.2)[1].min() >= 0.49
  apart = run(lambda _: [seen(80)], 10, look_seconds=0.2)[1]
  assert 0.33 <= apart.min() and apart.max() < 0.39


def test_a_turn_felt_by_the_device_forgets_the_limit():
  def limits(valid):
    made, time, sent = reader(networks=lambda look: [seen(80)] if look < 6 else [], yaw_rate=-0.4)
    made.messages.valid["deviceMotion"] = valid
    for _ in range(300):
      made.tick()
      time[0] += 0.02
    return [state[1] for state in sent]
  assert 80 in limits(True) and limits(True)[-1] == 0
  assert limits(False)[-1] == 80


def test_the_next_drive_shows_the_limit_before_any_sign(tmp_path):
  place = SimpleNamespace(latitude=10.0, longitude=20.0, bearingDeg=0.0, horizontalAccuracy=3.0, fused=True, gpsOK=True)

  def drive(networks, meters=300):
    place.latitude = 10.0
    made, time, sent = reader(networks=networks, memory=RoadMemory(tmp_path / "saved" / "roads.jsonl"), place=place)
    for _ in range(int(meters / 0.4)):
      made.tick()
      time[0] += 0.02
      place.latitude += 0.4 / METERS_PER_DEGREE
    made.memory.save(time[0])
    return [(state[1], state[5]) for state in sent]
  assert set(drive(lambda look: [seen(80)] if look < 6 else [])) == {(0, False), (80, False)}
  assert (tmp_path / "saved" / "roads.jsonl").exists()
  again = drive(lambda _: [])
  assert again[0] == (0, False) and again[25] == (80, True) == again[-1]
  place.gpsOK = False  # In a tunnel: only an estimate of where we are.
  assert set(drive(lambda _: [])) == {(0, False)}
  place.gpsOK, place.fused = True, False
  assert set(drive(lambda _: [])) == {(0, False)}


def test_a_sign_read_only_twice_is_shown_but_not_remembered():
  known = [0]
  made, time, sent = reader(networks=lambda look: [seen(60, sure=0.94)] if look < 2 else [], place=SimpleNamespace(fused=False),
                            memory=Memory(update=lambda _now, _position, _speed, limit, _meters: (limit or known[0], not limit and known[0] > 0)))
  told, update = [], made.memory.update
  made.memory.update = lambda *given: told.append(given[3]) or update(*given)
  for _ in range(60):
    made.tick()
    time[0] += 0.02
  assert sent[-1][1] == 60 and not sent[-1][5] and set(told) == {0}
  known[0] = 80  # What earlier drives agreed on is trusted more.
  for _ in range(20):
    made.tick()
    time[0] += 0.02
  assert sent[-1][1] == 80 and sent[-1][5]


def pass_a_sign(above_road, aside=4.0, pitch=-0.046, yaw=0.0, speed=15.0, calibrated=True, slope=0.0):
  """The limit after driving past an 80 at this height. `slope`: how much our road climbs towards it."""
  limit, now, seen_it = SpeedLimit(), 0.0, 0
  for ahead in np.arange(40.0, 4.0, -speed * 0.15):
    size = 0.75 * STRIP_FOCAL / ahead
    x, y = straight_ahead(pitch, yaw)
    x, y = x + aside * STRIP_FOCAL / ahead, y - (above_road - 1.3 + slope * ahead) * STRIP_FOCAL / ahead
    if size >= 12 and 0 < y < STRIP_SIZE[1] and x < STRIP_SIZE[0]:
      seen_it += 1
      limit.update(now, [Sighting(80, 0.95, x, y, size)], speed, 0.0, (pitch, yaw) if calibrated else None)
    now += 0.15
  assert seen_it >= 3
  return limit.limit


@pytest.mark.parametrize("pitch", [-0.06, 0.0, 0.03])
def test_signs_of_a_road_above_us_do_not_count(pitch):
  assert [pass_a_sign(height, pitch=pitch) for height in (1.5, 2.2, 3.0, 3.8)] == [80] * 4
  assert pass_a_sign(5.5, pitch=pitch) == 0
  assert pass_a_sign(2.5, pitch=pitch, slope=0.05) == 80  # Our own road climbs.


@pytest.mark.parametrize("yaw", [-0.03, 0.0, 0.03])
def test_signs_right_over_our_lane_count(yaw):
  for aside in (-1.5, 0.0, 1.5):
    assert pass_a_sign(5.5, aside=aside, yaw=yaw, speed=10.0) == 80
  for aside in (-4.0, -2.6, 2.6, 4.0):
    assert pass_a_sign(5.5, aside=aside, yaw=yaw, speed=10.0) == 0


def test_before_the_camera_is_calibrated_every_sign_counts():
  assert pass_a_sign(5.5, calibrated=False) == 80


def test_the_reader_uses_the_calibration():
  for pitch, shown in ((None, 80), (-0.046, 0)):
    made, time, sent = reader(networks=lambda _: [seen(80, y=20.0, size=18.0)], pitch=pitch)
    for _ in range(100):
      made.tick()
      time[0] += 0.02
    assert sent[-1][1] == shown


def test_a_broken_memory_does_not_stop_the_reading():
  def broken(*_):
    raise OSError("no space left")
  made, time, sent = reader(memory=Memory(update=broken), place=SimpleNamespace(fused=False))
  for _ in range(100):
    made.tick()
    time[0] += 0.02
  assert made.memory is None and sent[-1][1] == 80 and not sent[-1][5]


def test_nothing_is_searched_while_standing_and_a_failure_starts_over():
  made, time, sent = reader(speed=0.0)
  for _ in range(50):
    made.tick()
    time[0] += 0.02
  assert made.networks is None and sent and all(state[4] == [] for state in sent)
  made, time, sent = reader()
  for _ in range(int(3 * INTERVAL_SECONDS / 0.02)):
    made.tick()
    time[0] += 0.02
  assert made.limit.limit == 80
  made.failed()
  made.tick()
  assert made.limit.limit == 0 and sent[-1][1] == 80


def ring(x, y, middle, width, height, stroke):
  """Where an oval line is; x and y in digit heights."""
  outer = (x / (width / 2)) ** 2 + ((y - middle) / (height / 2)) ** 2 <= 1
  return outer & ((x / (width / 2 - stroke)) ** 2 + ((y - middle) / (height / 2 - stroke)) ** 2 >= 1)


DIGITS = {"0": lambda x, y: ring(x, y, 0, 0.62, 1, 0.15), "1": lambda x, y: (abs(x) < 0.08) & (abs(y) < 0.5),
          "8": lambda x, y: ring(x, y, -0.23, 0.56, 0.54, 0.14) | ring(x, y, 0.2, 0.64, 0.6, 0.14)}


def drawn_sign(text, size):
  """A sign on a plain grey-blue picture of STRIP_SIZE, its middle at x 300, y 70."""
  finer = 8
  y, x = (np.mgrid[:STRIP_SIZE[1] * finer, :STRIP_SIZE[0] * finer] + 0.5) / finer
  far = np.hypot(x - 300, y - 70) / (size / 2)
  picture = np.full((*x.shape, 3), (150, 130, 120), np.float32)
  picture[far < 1] = (45, 35, 190)
  picture[far < 0.8] = (235, 235, 235)
  height, apart = size * 0.42, 0.72 if len(text) == 2 else 0.6
  for i, digit in enumerate(text):
    picture[DIGITS[digit]((x - 300) / height - apart * (i - (len(text) - 1) / 2), (y - 70) / height)] = (25, 25, 25)
  return picture.reshape(STRIP_SIZE[1], finer, STRIP_SIZE[0], finer, 3).mean((1, 3)).round().astype(np.uint8)


@pytest.mark.parametrize("text", ["80", "100"])
@pytest.mark.parametrize("size", [24, 36])
def test_the_shipped_networks_read_a_drawn_sign(library, text, size):
  sightings = [s for s in SignNetworks(library)(drawn_sign(text, size)) if s.sure > 0.9]
  assert [s.limit for s in sightings] == [int(text)]
  assert abs(sightings[0].x - 300) < 4 and abs(sightings[0].y - 70) < 4 and 0.7 < sightings[0].size / size < 1.4


def test_the_shipped_networks_find_nothing_on_an_empty_road(library):
  assert not SignNetworks(library)(np.full((*STRIP_SIZE[::-1], 3), 120, np.uint8))
