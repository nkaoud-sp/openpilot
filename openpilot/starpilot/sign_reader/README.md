# Speed limit signs (test)

Reads round speed limit signs, in Western and Arabic numerals, with the front wide camera and shows the last one next to the set
speed. That is for the screen only, unless "Use Speed Signs as Max Speed (Test)" is on too.

Turn it on in Settings, Tweaks, "Read Speed Signs (Test)". It is off by default.

## How it works

Up to six or seven times a second, `runtime.py` takes the newest wide picture and

1. cuts out a strip straight ahead and shrinks it to 640 x 144 (`network.prepare_strip`). At night it is brightened first;
2. searches the strip for signs with a small network;
3. reads the number on each find with a second one, which can also answer "not a speed limit";
4. shows a number once the same sign was read the same way more than once, with little disagreement (`limit.py`).

Once something may be a sign, the looks come up to ten times a second while it is in view.

A limit is forgotten after 3 km without another sign, or after a turn into another road (felt by the device's own motion sensor).

Limits are remembered (`memory.py`): while one applies, points along the road are saved with our direction, so the next time it is shown
at once, paler, before any sign or without one. Only a sign read three times, or twice very clearly, is saved. A sign read now comes first, unless the remembered one stood nearer to where we are.

A sign can be managed by touching it on the driving screen (big screen only):

- A tap ignores it from now on. It turns grey, the limit before it applies again, and the same number read at that place on a later drive is
  ignored too. Without a good GPS position when it was read this holds for the one drive only. A tap on the grey sign uses it again.
- Holding it for two seconds deletes what is saved of it. It is learned again the next time it is read.

The touch goes to the reader as `speedSignTouch`. Ignored signs are saved in the same file, apart from the limits that apply.

The points stay on the device, in `/data/media/0/speed_limits/roads.jsonl`, and are not in the recordings. A wrong number is remembered too,
until later drives read it right or it is deleted with "Saved Speed Limits" in the settings. Roads side by side in the same direction,
closer than about 15 m, or above each other, cannot be told apart.

Both networks run on the little processor cores at the lowest priority (`small_net.cc`), so the car tracker and openpilot always go
first. Neither the DSP nor the GPU is used. When looks take long, they come further apart instead of using more of the processor.

`python -m openpilot.starpilot.sign_reader.bench` times one look on the device. While driving with the tracker, a look took 162 ms on a C3X before the
loops of `small_net.cc` were rewritten; the recordings tell how long each look takes now.

## As max speed

`max_speed.py`, run by the longitudinal planner, holds openpilot at 5 km/h over the last sign. The driver's set speed stays the upper limit,
and the MAX on the screen shows the lower of the two. Signs read clearly in this drive count, and remembered limits. A limit under
half our speed is ignored. The last sign stays until the next one, also after a turn, since the set speed may be too fast there. Raising
the set speed while a sign holds us below it ignores that sign until the next, or until a different remembered limit. Going faster than the sign's max with
the accelerator does the same, but the speed on letting go is the max speed then, and the brake ends it. The set speed is the upper limit there too.
A sign read while already on the accelerator counts. Braking is the cruise control's own, at most 0.5 m/s².

## What it does not know

- Which road a sign belongs to: a slip road's or a service road's sign is shown like our own.
- Signs more than about 4 m above our road, unless they hang right over our own lane: they are taken for signs of a road above us.
  Overhead signs leave the searched strip early, some 15 m before us, so they are often missed.
- That a limit ended, unless another speed limit follows.
- Square or electronic signs.

## Building and training

`libsmall_net.so` is `small_net.cc` built for the device; it is in the repository because the device does not build it:

```bash
aarch64-linux-gnu-g++ -O3 -ffast-math -march=armv8-a -mtune=cortex-a55 -shared -fPIC -Wall -s -o libsmall_net.so small_net.cc
```

`signs.bin` holds both networks. `openpilot/tools/sign_reader` trains them on drawn signs only, pasted on pictures from our own
recordings. Real signs from those recordings were used for checking, never for training.
