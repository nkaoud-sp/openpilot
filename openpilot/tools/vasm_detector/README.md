# Side-window car detector (experimental)

Trains a small vehicle detector for the wide and cabin cameras: the first step from V-ASM's per-window yes/no towards
tracking a car from one camera to the other. Offline tooling only; "Live on the DSP" below says what runs on the device.

## Recordings

Settings > Tweaks > "Record for V-Tracker" records all three cameras, parked or driving. While parked afterwards, the device
makes one zip per five minutes in `/data/media/0/vasm_recordings` (`starpilot/spot_monitor/recording_export.py`): the four
side windows, speed, steering, blinkers, the driving model's lane lines, the camera calibration, the car's own blind-spot sensors
and V-ASM's output. Once a minute is safely in its zip, its original is deleted, unless something could not be copied or it was bookmarked.
With Settings > Developer >
"copyparty Service" on, download it from `http://DEVICE_IP:8080/vasm`. Recordings can show people and plates: do not commit them.

## Tracking

`starpilot/spot_monitor/side_tracker.py` follows each car in metres across both cameras. To see it on a recording:

```
python -m openpilot.tools.vasm_detector.track RECORDING.zip [MORE.zip ...] detector.onnx OUT.mp4
```

On the first recording (one minute, parked, detector `v1`), nine cars passed on the left, four with our traffic and five
oncoming. All nine were followed as one car from one camera to the other, also at 10 Hz. With 30% of detections removed,
35 of 36 at 20 Hz and 31 of 36 at 10 Hz. The lens model and the pillar positions come from this same recording, so it is
not an independent test.

The tracker uses the two cameras and our own speed. It must not use the car's blind-spot sensors (BSM): recordings hold
them only to check results against.

On 16 minutes of daytime driving, up to 115 km/h, same car and detector:

- BSM warned 24 times (21 left, 3 right). The tracker flagged a car during all 24, V-ASM during 18.
- On the left the tracker is usually about 3 s later than BSM. BSM sees cars coming from behind; the cameras cannot until
  they are about 5 m behind us.
- BSM warned only 3 times on the right, where we were mostly overtaking, so the right side was checked by eye. Most alerts
  were real vehicles.
- Trucks are the main weakness. In 96 random right-side moments without an alert, two showed a truck close beside us.
- False alerts come mostly from walls, barriers and shadows. `TRUSTED` removes some of them; it was chosen on this same
  drive. Higher values removed more, but also dropped real trucks.

A further 17 minutes of the same drive, not used to choose any setting:

- BSM warned 18 times (13 left, 5 right). The tracker flagged a car during all 18, V-ASM during 16.
- Judged by eye from one frame each, about 8 of the 59 other right-side alerts and 2 of 9 on the left had no vehicle
  there. The longest, 21 s, was a wall the wide detector kept reporting next to the pillar.
- `TRUSTED` removed 14 alerts. None of them showed a vehicle beside us.
- Two of 96 random right-side moments without an alert showed a truck nearby; none of 96 on the left showed a close vehicle.

The numbers above are for detector `v1`, trained on comma10k only, with the settings of that time. Detector `v2` adds 1,898
frames of a third drive, labelled by eye (`train --extra FOLDER --epochs 16`). On all 33 minutes above, none of them trained on:

| | `v1` | `v2` |
|---|---|---|
| Trucks found in the right cabin window, at 0.4 | 16/32 | 32/32 |
| Cars found in the right cabin window, at 0.4 | 61/66 | 65/66 |
| Close vehicles found by the wide camera, right, at 0.4 | 33/41 | 38/41 |
| Empty moments flagged, cabin / wide, at 0.4 | 0/581, 10/295 | 9/581, 17/295 |
| BSM warnings during which the tracker flagged a car | 42/42 | 41/42 |

- The moments were labelled by eye before `v2` existed. A few "empty" wide ones turned out to hold a vehicle.
- `v2` is surer of real cars, but also marks walls and fences that fill the window, so `TRUSTED` went from 0.25 to 0.45 and
  `TRUST_TIME` from 0.4 to 0.25 s. That was chosen on these same drives. It removes most of the false alerts `v2` adds,
  and three short alerts on real vehicles, one of them close beside us (29:29).
- The missed warning (28:14.8): a close car took over the track of a farther one, so it was placed too far away.
- On comma10k's held-out windows `v2` is about the same: AP50 0.739 cabin, 0.599 wide.

### Without a car

On the device, parked or on a desk, this plays a recorded minute through the real DSP at the live speed and prints how busy it is:

```
cd /data/openpilot && python -m openpilot.tools.vasm_detector.bench
```

Nothing else runs then, so a drive will be somewhat slower. The boxes go to `tracker_bench.json.gz` next to the recordings.

### Next lane or further away

A vehicle counts as being in the next lane if its near side is less than 5 m from the cameras. Its distance used to come from its
size alone, with every vehicle taken for a 1.75 m high car, so trucks were placed too near. Now:

- The wide camera's box ends where the wheels meet the road, and lower means nearer. `CAMERA_HEIGHT` and `CAMERA_PITCH` are fitted
  to this car's drives; for ordinary cars the wheels are then within about 0.6 degrees of the prediction half of the time.
- Each vehicle is followed as a car, a van and a truck at once. Only the wheels can settle it; until then it is taken for a car.
- Unsure counts as the next lane, on purpose: a needless warning is better than a missing one.

The same drives and detections at 10 Hz, before and after. The settings were chosen on these drives, so this is not an independent test:

| | before | after |
|---|---|---|
| BSM warnings with no alert (44, some split in two) | 2 | 0 |
| Clear next-lane vehicles, labelled by eye, called further away | 2/20 | 2/20 |
| Clear further-away vehicles, labelled by eye, called next lane | 0/19 | 0/20 |
| Known false alerts | 12 (27 s) | 14 (26 s) |
| All alerts together | 412 s | 452 s |

- The missed warning at 28:14.8 is caught.
- Four alerts of a second or more went away. By eye those vehicles are in the second lane or further, for one truck by measuring the
  lane line and its wheels.
- About twenty alerts are new, mostly close vehicles. The longest, 8 s on the left at 7:36, is a wall.

The driving model's lane lines and road edges (`starpilot/spot_monitor/side_lanes.py`) now replace the fixed 5 m when they are clear.
They come from the cameras too. On 31 minutes of driving with a car that was recognized:

- The far line of the lane beside ours is clear (probability over 0.5) 44% of the time on the left and 32% on the right. The lane then
  measures 3.4 to 4.1 m and the line moves about 7 cm between readings. Otherwise our own line plus 3.7 m is used, and without that, 5 m.
- A road edge within 3.2 m of the cameras leaves no room for a car, so nothing there counts. During the 44 BSM warnings the edge was
  never nearer than 5.5 m. It has to last 15 m of driving, as the blind spot is behind the cameras.
- BSM warnings with no alert stay at 0 of 44, and known false alerts at 14 (26 s): those are mostly on city streets that do have room.
- Four alerts went away for vehicles beyond the line, and one for cars on a service road behind a kerb. About nine short ones are new;
  the three looked at are vehicles just beyond a faint line.
- Seen with the lines drawn in, three of the 20 "next lane" labels above were wrong: those vehicles are in the second lane, as the
  tracker says.

### Detector v3

Most false alerts were one box around a whole window of wall, gate, hedge or bridge pillar, or the driver's hand. `v3` goes on training from `v2`
(`train DATA v2.onnx v3.onnx --extra ... --epochs 5 --rate 1.5e-4`) with 275 of `v2`'s own mistakes marked "hard" and 510 clear vehicles,
labelled by eye. To test on windows not trained on, two trial versions were each trained without one half of the 31 minute drive and
judged on that half. At a look every 150 ms, starting on each of the three possible frames:

| | `v2` | trial `v3` |
|---|---|---|
| BSM warnings with no alert (44) | 0, 0, 0 | 0, 0, 0 |
| Known false alerts | 13, 14, 16 (21 to 30 s) | 9, 10, 8 (10 to 12 s) |
| Trucks / cars in the right cabin window, at 0.4 | 32/32, 65/66 | 30/32, 66/66 |
| Close vehicles, wide camera, right, at 0.4 | 38/41 | 37/41 |
| Empty moments flagged, cabin / wide, at 0.4 | 9/581, 17/295 | 3/581, 7/295 |

The drive's known false alerts were found with earlier versions, so new kinds would not be counted. `v3` itself is trained on both halves;
on the same drive it misses none of the 44 either. Its 8-bit weights change scores by 0.018 on average, 0.058 at worst.

Two weak spots of the tracker showed up on the way, and are fixed with a test each:

- Without wheels in view a car can slowly pass for a truck two lanes over. Size is now judged only while wheels are seen.
- A track of something far off could take over a car coming out from behind the pillar and keep it far away. A box that fits its track badly
  is now also read as a nearer car, whose size is learned anew. Alerts start about 0.3 s earlier; they last 35 to 55 s longer in all over the drive.

### Detector v4, for the night

The first night drive with the live tracker (48 minutes, city to 120 km/h) showed two weak spots of `v3`: fast cars smeared to a streak of
light, and boxes around a blurred, empty cabin window. `v4` goes on training from `v3` (`--epochs 5 --rate 1.5e-4`) with 1,033 windows of that
drive, labelled by eye: 563 with vehicles, 470 that `v3` got wrong. To test on windows not trained on, two trial versions each left out every
other five minutes and were judged on those. "Overtakers" are cars that passed us in the next lane, with a BSM warning:

| Night | `v3` | trial `v4` |
|---|---|---|
| Overtakers without a warning (86) | 3 | 1 |
| BSM warnings with no alert (113), mostly cars still behind us | 6 | 7 |
| Alerts without BSM while moving, left / right | 228 / 689 s | 158 / 496 s |

- Of 75 alerts that went away and were looked at, two showed a vehicle beside us for more than a second: both trucks in the second lane, now
  measured as such.
- `v4` itself, on two day drives (50 minutes) not trained on: 0 of 42 overtakers without a warning, as before; BSM warnings with no alert 3 of 94
  instead of 4. Alerts without BSM: 835 s instead of 810 s, so by day there is no gain.
- Overtakers are counted from the tracker's own record of the live drive, so a car it never saw is not among them.
- Its 8-bit weights change scores by 0.034 on average, 0.103 at worst, and it finds all 412 boxes over 0.35 of 72 looks, with none extra. The
  calibration list has 30 more batches, from the night drive.

YOLOX-l cannot label these recordings for retraining: on most close trucks it boxes our own cabin instead.

Not yet tried: rain, motorcycles, another car.

Known limits: a hand over the cabin camera can look like a car beside us, a car in the second lane can count as the next
lane for a moment when it first appears, and a car further back than about 5 m is hidden by the rear pillar.

## Model

The network is NanoDet-Plus-m (Apache 2.0), a ShuffleNetV2 like V-ASM, cut to one class and 320x256 input. It looks at
one side window at a time; `starpilot/spot_monitor/side_windows.py` holds the windows. Training data is comma10k (MIT): masks from `masksd`
(cabin) and the fisheye half of `masks2` (wide), turned into boxes with help from YOLOX-l (Apache 2.0).

## Live on the DSP

Tweaks > "V-Tracker: Cars Around You (Test)" runs `v4` and the tracker from the next drive, as the process `v_tracker`. It is a feature of its
own, with its own settings (`starpilot/spot_monitor/tracker_settings.py`). V-ASM needs the DSP too, so turning one on turns the other off.
It never controls the car. Each vehicle in the next lane is drawn from above at that edge of the screen, to scale: at the top
some 30 m ahead, at the bottom alongside, white while followed and red in the blind spot (`onroad/tracker_bars.py`, `onroad/silhouettes.py`).
The surer the tracker is of it, the more solid; a red one is never fainter than 60%. `starpilot/spot_monitor/tracker_runtime.py` is the loop,
`tracker_inference.py` prepares the windows and decodes the boxes, `tracker_runner.cc` runs the network, on the DSP only.

First run on a comma 3X, on a desk (one recorded minute, 600 looks): it loads in 0.7 s and finds 1198 of the 1201 boxes the original
network finds at a score over 0.3, with one extra. A look took 175 ms, 60 of them the tracker, too long for the 10 looks a second
it then made. Since then:

- The tracker compares all cars with all boxes at once, with the same results in 40% of the time (on a PC).
- The four pictures are prepared on three cores at once.
- It looks every 150 ms and follows a car from its third sighting, not its fourth. On the 31 minutes above that still misses none of
  the 44 BSM warnings, with 12 known false alerts instead of 14. At 200 ms it missed two. Looking through the two cameras in turns
  missed one.

Second run, same minute: 106 ms a look, 115 at the slow end (pictures 26, DSP 57, boxes 6, tracker 17), so 71% busy. Nothing else runs on
a desk; on a drive the status line on the screen shows it: `tracker valid, N ms a look, busy N%`. Busy must stay under 100.
With `v3` it is 72% busy (108 ms, 119 at the slow end), and the DSP finds 1320 of the 1322 boxes the original network finds, with none extra.

Making `starpilot/assets/vision_models/vasm/tracker.dlc`, with the tools of the SNPE 1.59.0.3230 SDK, which also made `vasm.dlc`:

```
python -m openpilot.tools.vasm_detector.export_dsp detector.onnx dsp.onnx
snpe-onnx-to-dlc -i dsp.onnx -o float.dlc
snpe-dlc-quantize --input_dlc float.dlc --input_list calibration.txt --output_dlc tracker.dlc --axis_quant
CXX=aarch64-linux-gnu-g++ python -m openpilot.starpilot.spot_monitor.build_dsp_runner --assets starpilot/assets/vision_models/vasm --tracker
```

`export_dsp` fixes the batch to the four windows, ends the network at its last convolutions, and rewrites the layers SNPE would
compute differently. The calibration list was 60 batches of four windows, normalized float32 in NHWC order.

Checked before that, off the DSP:

- SNPE 1.59 on a PC, 8-bit weights but float activations: scores move by 0.015 on average, 0.065 at worst. At a score of 0.4,
  trucks 31/32, cars 65/66, close vehicles from the wide camera 38/41. SNPE lists every layer as supported by the DSP.
- onnxruntime with simulated 8-bit weights and activations: trucks 32/32, cars 65/66, close vehicles 37/41.
- The device's runner and 1.61 library, emulated on a PC with SNPE's CPU mode: the boxes match the original network's.
- Four 30-second pieces of a recorded drive through the live loop, with the network in onnxruntime: warnings agree with the offline
  tracker in 98.5% of the looks.

tinygrad's DSP backend is not an alternative for now: emulated, one window took about 3 billion instructions.

## Reproduce

Needs `torch onnx onnxruntime onnx2torch opencv-python-headless`. Run from the repository root. About an hour on four CPU cores.

- comma10k checkout: folders `masksd`, `imgsd`, `masks2`, `imgs2`
- `yolox_l.onnx`: YOLOX release 0.1.1rc0
- `nanodet-plus-m_320.onnx`: NanoDet release v1.0.0-alpha-1

```
python -m openpilot.tools.vasm_detector.prepare COMMA10K yolox_l.onnx DATA
python -m openpilot.tools.vasm_detector.train DATA nanodet-plus-m_320.onnx detector.onnx --epochs 25
python -m openpilot.tools.vasm_detector.evaluate DATA detector.onnx
```

## First result

Held-out windows. "Caught" is the share of windows with a close vehicle that were flagged, at the threshold which lets
5% of empty windows raise a false alarm.

| Camera | Model | AP50 | Caught | Close-vehicle windows | Empty windows |
|---|---|---|---|---|---|
| cabin | stock NanoDet | 0.150 | 9% | 110 | 87 |
| cabin | fine-tuned | 0.747 | 91% | 110 | 87 |
| wide | stock NanoDet | 0.409 | 45% | 29 | 49 |
| wide | fine-tuned | 0.608 | 90% | 29 | 49 |

At one fixed threshold of 0.4: cabin 98/110 caught with 1/87 false alarms, wide 22/29 with 0/49.

Read these with care:

- The test set is small, especially for the wide camera, and its "caught" threshold is chosen on the same windows.
- Cabin images have no car id, so the same car can be in both training and test. Expect less in an unseen car.
- Test boxes come from the same labelling as training boxes. Some parked scooters are labelled as vehicles.
- These are single images. Nothing here measures tracking, or compares with V-ASM on the same frames.
- Not yet run through SNPE or on the DSP. Quantization may cost accuracy.

## First drive with the live tracker

20 minutes of city driving, new to the detector, compared against the car's own blind-spot sensors afterwards (never used by the tracker).

- 45 warnings from the car. Two got none from the tracker with nothing in the pictures near us, one was a car two lanes over. (Replayed with the
  detections of `tracker.dlc`'s ONNX source, every third frame.)
- Standing traffic was the big gap, and the car's sensors stay quiet there too, so comparing with them did not show it. Of 479 s below 4 m/s with a
  car plainly beside us in the cabin camera, 42 s had a warning. Two causes, both fixed, now 470 s:
  - Only cars moving forward counted, to leave out parked ones. Below 4 m/s of our own, standing cars now count too (`Track.in_traffic`).
  - A weak box of the queue ahead in the wide camera could pull a track away from a car the cabin camera plainly saw. Both cameras are now compared
    before either moves a track.
- Still open: rows of parked cars behind the kerb on the right, passed at 40 to 90 km/h, are often followed as if they were one car driving along.

### One bar for each car

`starpilot/spot_monitor/side_bars.py` decides which followed cars get a bar on the screen. It does not touch warnings. On the first two
drives with the live tracker (50 minutes), of the 24228 looks at one side with a bar:

| | before | after |
|---|---|---|
| Two bars less than 4.5 m apart, where two cars do not fit | 8675 | 3023 |
| Two bars overlapping on the screen (8.5 m) | 10584 | 7104 |
| A bar warning | 15344 | 15344 |

Most of the overlaps left were bars 4.5 to 8.5 m apart: cars in a queue stand closer together than a bar was tall. Bars are now 10% of the
screen's height instead of 20%, 3.8 m of road. On three drives (98 minutes) bars then touch in 5598 of 40451 looks instead of 11962.

### Motorcycles, and pictures instead of bars

The detector has one class, vehicle. The tracker guesses the size, and now also tries that of a motorcycle. YOLOX-l found 24 sightings of
motorcycles in the recordings, near boxes the detector had drawn, so any it missed altogether are not counted. Against where their wheels
touch the road (15 sightings, some 170 looks):

| | before | with a motorcycle's size |
|---|---|---|
| Followed too far to the side, median | 1.30 m | 0.76 m |
| More than 1 m too far | 60% | 35% |

The detector's boxes on riders are 1.2 to 1.3 m tall at that distance, not 1.6 m. It is weak on motorcycles: `v4` finds them in 126 of 170
looks (74%) when they are near (24 or more of the window's 256 rows tall), in 40 of 142 further away, and 3 of 22 never (IoU 0.4, score 0.25). Replaying three drives (98 minutes): the same 1 of 128 overtakers and
10 of 207 warnings of the car's own sensors missed as before, and 1536 s instead of 1489 s of warnings those sensors did not share.

The size alone is a poor guess of the kind: 100 of 109 "motorcycles" and 5 in 6 "trucks" were cars. So for the picture, a motorcycle must also
look narrow while ahead of us, and a truck tall above its wheels (`Track.kind`). In those drives 9 are then drawn as motorcycles, 3 of them
rightly, and 30 as trucks, 16 rightly (trucks, buses, box vans); most of the rest are cars half hidden in a queue. Most motorcycles are drawn as
cars. Warnings do not use the kind. Doing better takes a detector trained on kinds.
