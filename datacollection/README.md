# Sign letter data collection

The first version uses Python and OpenCV (`cv2`) for webcam capture, preview, and image saving. It does not need a separate hand-tracking library: you position the hand inside the guide box, and the collector saves that square crop.

## Setup

```powershell
py -m pip install -r requirements.txt
```

## Capture examples

```powershell
py datacollection/collect.py --label A
```

Press **Space** to save the current crop and **Q** to quit. Images are saved as `dataset/A/00001.jpg`, `dataset/A/00002.jpg`, and so on. Run the command again with a different `--label` for each letter. Use varied hand positions, lighting, and backgrounds; keep the hand fully inside the green square.

The preview is mirrored for easier positioning. Captures are mirrored too, so use the same convention when training and running inference. Letters that require motion, such as J and Z in ASL, use clip mode below.

## Capture motion clips

Clip mode records short clips of hand landmarks for letters that need movement (J, Z) and for a `NONE` class:

```powershell
py datacollection/collect.py --mode clip --label J
py datacollection/collect.py --mode clip --label Z
py datacollection/collect.py --mode clip --label NONE
```

Press **Space** to start a clip. A 1 s countdown appears, then 1.5 s is recorded (a red progress bar shows the recording). Press **D** to delete the last clip saved in this run, and **Q** to quit. Detected landmarks are drawn on the preview so you can see whether tracking holds during the motion.

Each clip is saved as `dataset_dynamic/<LABEL>/00001.npz`, `00002.npz`, and so on. MediaPipe runs in VIDEO mode, which tracks the hand across frames. One hand is tracked. Each file contains:

| Key | Shape | Meaning |
| --- | --- | --- |
| `landmarks` | T×21×3 | MediaPipe image-normalized x, y, z; NaN where no hand was found |
| `world_landmarks` | T×21×3 | MediaPipe metric 3D landmarks centred on the hand; NaN where no hand was found |
| `present` | T | whether a hand was detected in that frame |
| `handedness`, `handedness_score` | T | MediaPipe's handedness label and score for the mirrored frame |
| `timestamps_ms` | T | frame time from the start of the clip; T depends on the webcam's frame rate |
| `label`, `clip_id`, `frame_width`, `frame_height`, `mirrored` | scalar | clip metadata |

Load a clip with `numpy.load("dataset_dynamic/J/00001.npz")`.

Clips where the hand is found in fewer than 80% of frames are rejected and not saved. Options:

- `--duration 2.0`: seconds per clip (default 1.5)
- `--countdown 0.5`: seconds between Space and recording (default 1.0)
- `--min-detected 0.9`: required fraction of frames with a hand (default 0.8)
- `--save-video`: also save the mirrored frames as `00001.mp4`, so landmarks can be re-extracted later

What to record:

- **J / Z**: do the full motion once per clip, starting from the handshape. Vary the speed and the start time a little within the window, as well as position, distance and lighting.
- **NONE**: anything that is not J or Z, so the live model learns when *not* to fire. Hold static letters still (especially I, D and X, which look like the start of J or Z), move between letters, rest your hand, or move it around without signing.
- Aim for 50–100 clips per class across several sessions. As with images, use clip-ID ranges to mark sessions (for example 81–100 recorded on another day) so one session can be held out for evaluation.

Add to dataset
py datacollection/collect.py --label "capital letter"
py datacollection/collect.py --mode clip --label "capital letter or NONE"


