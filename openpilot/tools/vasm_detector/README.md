# Side-window car detector (experimental)

Trains a small vehicle detector for the wide and cabin cameras: the first step from V-ASM's per-window yes/no towards
tracking a car from one camera to the other. Offline tooling only. Nothing here runs on the device or changes V-ASM.

## Recordings

Settings > Tweaks > "Record for V-ASM" records all three cameras, parked or driving. While parked afterwards, the device
makes one zip per five minutes in `/data/media/0/vasm_recordings` (`starpilot/spot_monitor/recording_export.py`): the four
side windows, speed, steering, blinkers, the car's own blind-spot sensors and V-ASM's output. With Settings > Developer >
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

YOLOX-l cannot label these recordings for retraining: on most close trucks it boxes our own cabin instead.

Not yet tried: night, rain, motorcycles, another car.

Known limits: a hand over the cabin camera can look like a car beside us, a car in the second lane can count as the next
lane for a moment when it first appears, and a car further back than about 5 m is hidden by the rear pillar.

## Model

The network is NanoDet-Plus-m (Apache 2.0), a ShuffleNetV2 like V-ASM, cut to one class and 320x256 input. It looks at
one side window at a time; `starpilot/spot_monitor/side_windows.py` holds the windows. Training data is comma10k (MIT): masks from `masksd`
(cabin) and the fisheye half of `masks2` (wide), turned into boxes with help from YOLOX-l (Apache 2.0).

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
