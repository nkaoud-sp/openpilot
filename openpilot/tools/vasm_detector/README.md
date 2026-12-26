# Side-window car detector (experimental)

Trains a small vehicle detector for the wide and cabin cameras: the first step from V-ASM's per-window yes/no towards
tracking a car from one camera to the other. Offline tooling only. Nothing here runs on the device or changes V-ASM.

The network is NanoDet-Plus-m (Apache 2.0), a ShuffleNetV2 like V-ASM, cut to one class and 320x256 input. It looks at
one side window at a time; `crops.py` holds the windows. Training data is comma10k (MIT): masks from `masksd`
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
