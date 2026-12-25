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
py datacollection/collect.py --mode clip
py datacollection/collect.py --mode clip --label J
```

Press **Space** to start a clip. A 1 s countdown appears, then 1.5 s is recorded (a red progress bar shows the recording). Press **D** to delete the last clip saved in this run, and **Q** to quit. Detected landmarks are drawn on the preview so you can see whether tracking holds during the motion.

Every clip goes into one folder, `dataset_dynamic/00001.npz`, `00002.npz`, and so on, whatever is signed in it; the letters are labelled afterwards with `replay.py`. `--label` is optional in clip mode: it only stores a tag (a letter or `NONE`) in the clip, which `--label` in `checkclips.py` and `replay.py` can filter on. MediaPipe runs in VIDEO mode, which tracks the hand across frames. One hand is tracked. Each file contains:

| Key | Shape | Meaning |
| --- | --- | --- |
| `landmarks` | T×21×3 | MediaPipe image-normalized x, y, z; NaN where no hand was found |
| `world_landmarks` | T×21×3 | MediaPipe metric 3D landmarks centred on the hand; NaN where no hand was found |
| `present` | T | whether a hand was detected in that frame |
| `handedness`, `handedness_score` | T | MediaPipe's handedness label and score for the mirrored frame |
| `timestamps_ms` | T | frame time from the start of the clip; T depends on the webcam's frame rate |
| `label`, `clip_id`, `frame_width`, `frame_height`, `mirrored` | scalar | clip metadata |

Load a clip with `numpy.load("dataset_dynamic/00001.npz")`.

Clips where the hand is found in fewer than 80% of frames are rejected and not saved. Options:

- `--duration 2.0`: seconds per clip (default 1.5)
- `--countdown 0.5`: seconds between Space and recording (default 1.0)
- `--min-detected 0.9`: required fraction of frames with a hand (default 0.8)
- `--save-video` / `--no-save-video`: save the mirrored frames as `00001.mp4` next to the clip (on by default), so `replay.py` can show the real clip and landmarks can be re-extracted later

### Redo a specific clip

To re-record a bad clip without changing its ID:

```powershell
py datacollection/collect.py --mode clip --redo 39
py datacollection/collect.py --mode clip --redo 39,41,50-52
```

The listed IDs are recorded in order (the preview shows `REDO clip 00039` in yellow). Each accepted take replaces that clip. Its old `.npz`, `.mp4` and `.segments.csv` are moved to `dataset_dynamic_replaced/` as `00039_<date-time>.*`, so nothing is lost and the old segment labels don't stick to the new recording. A rejected take (too few hand frames) leaves the old clip in place. **D** right after a redo deletes the new take and puts the old clip back. The clip keeps its old tag unless you pass `--label`. Once every listed ID is done, further clips get new IDs as usual.

What to record:

- **J / Z**: do the full motion once per clip, starting from the handshape. Vary the speed and the start time a little within the window, as well as position, distance and lighting.
- **NONE**: anything that is not J or Z, so the live model learns when *not* to fire. Hold static letters still (especially I, D and X, which look like the start of J or Z), move between letters, rest your hand, or move it around without signing.
- Aim for 50–100 clips per class across several sessions. As with images, use clip-ID ranges to mark sessions (for example 81–100 recorded on another day) so one session can be held out for evaluation.

## Check recorded clips

`checkclips.py` reads the saved clips and helps you spot bad ones. With no options it prints a summary table of every clip in `dataset_dynamic`:

```powershell
py datacollection/checkclips.py
py datacollection/checkclips.py --label J
py datacollection/checkclips.py --label J --ids 1-20
py datacollection/checkclips.py dataset_dynamic/00003.npz
```

Columns: frame count, length in seconds, `hand%` (frames with a hand detected), `gap` (longest run of frames with no hand), handedness, and `motion`. Motion is the distance the tracked fingertip travels, in hand lengths (wrist to middle knuckle). The `notes` column flags low detection (under 90%), gaps of 5 or more frames, handedness flipping mid-clip, and J/Z clips that barely move (`--min-motion`, default 1.0).

Replay clips as an animated skeleton with a fingertip trail:

```powershell
py datacollection/checkclips.py --label J --play
py datacollection/checkclips.py --label J --play --speed 0.5 --auto-next
```

Keys: **Space** pause/resume, **N** or right arrow next clip, **P** or left arrow previous, **R** replay, **Q** or Esc quit. A clip loops until you move on, unless `--auto-next` is given.

Draw every selected clip's fingertip path on one picture, aligned at the start point, to spot outliers:

```powershell
py datacollection/checkclips.py --label Z --overlay
py datacollection/checkclips.py --label Z --overlay --save results/z_overlay.png
```

The traced fingertip defaults to the pinky tip (landmark 20) for J and the index tip (landmark 8) for everything else. Pick another with `--landmark 0-20`.

## Review and label clips frame by frame

`replay.py` steps through clips frame by frame and lets you mark which letter is signed where:

```powershell
py datacollection/replay.py dataset_dynamic/00039.npz
py datacollection/replay.py --label A
py datacollection/replay.py --label A --ids 30-60 --unlabeled
```

Labels are **segments**: a start frame, an end frame and a letter. Frames outside every segment count as transition or no sign. Mark only the part where the letter is clearly held (or, for J and Z, the whole motion) and leave the few fuzzy frames in between unlabelled.

To label a letter, go to its first frame and press **Enter** (start mark), go to its last frame, then press the **letter key**. With `--whole`, a letter key labels the entire clip instead (**Backspace** clears it, **Tab** uses the static model's most common prediction). The real clip (`.mp4`) is shown on the left and the landmark skeleton on the right, frame for frame; clips recorded without video show a placeholder on the left.

Under the timeline, the static model's suggested segments are shown (runs of at least 5 frames read as the same letter). Press **Tab** to copy them in, then fix them. They are only a starting point: the static model mixes up similar shapes such as A/T, G/P/Q and M/N, and it cannot see J or Z.

| Key | Action |
| --- | --- |
| Space | play / pause |
| ← → or `,` `.` | step one frame |
| `[` `]` | step 10 frames |
| Home / End | first / last frame |
| `-` `=` | slower / faster playback |
| Enter | set or clear the start mark |
| A–Z | with a start mark: label mark…current frame; inside a segment without a mark: change its letter |
| `1` / `2` | move the selected segment's start / end to the current frame |
| Backspace / Delete | delete the selected segment |
| Tab | add the suggested segments (only where frames are unlabelled) |
| Ctrl+Z or `/` | undo |
| `0` | save now (marks a clip with no letters as reviewed) |
| `<` `>` or PgUp / PgDn | previous / next clip |
| Esc | quit |

Click or drag on the timeline to jump to a frame. The selected segment (white outline) is the one the cursor is in, or the last one you created.

Segments are saved after every change, next to the clip as `00039.segments.csv`:

```text
start_frame,end_frame,label
0,16,B
22,47,A
```

Frame numbers start at 0 and both ends are included. A new segment overlapping one with the same letter merges with it; segments that only touch stay separate, so double letters (`L` then `L`) work. `--unlabeled` lists only clips that have no `.segments.csv` yet. Other options: `--no-suggest` (skip the static model), `--model path\to\model.joblib`, `--threshold 0.25` (minimum static-model confidence for a suggested frame) and `--min-run 5`.

Add to dataset
py datacollection/collect.py --label "capital letter"
py datacollection/collect.py --mode clip [--label "capital letter or NONE"]


