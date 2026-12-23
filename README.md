# Sign Letter Transcripting

Recognises ASL fingerspelling letters from a webcam. MediaPipe Hand Landmarker
finds the hand's 21 landmarks, the landmarks are normalised so position, size
and rotation don't matter, and a scikit-learn classifier names the letter.

The project has two parts:

- **Static letters:** 24 letters recognised from a single frame. `J` and `Z`
  are left out because they need movement. Data collection, training,
  evaluation and live webcam testing all work.
- **Motion clips:** tools to record short landmark clips (for J, Z and the
  transitions between letters), check their quality, and label frame by frame
  which letter is signed where. This is the data for recognising continuous
  spelling.

## How it works

```text
webcam / image
   │
   ▼
MediaPipe Hand Landmarker          21 points × (x, y, z)
   │
   ▼
normaliser (2D or 3D)              65 features, independent of position/size/rotation
   │
   ▼
classifier (SVM, RF, KNN or MLP)   letter + confidence, or UNCERTAIN
```

Two normalisers are available:

- **2D:** moves the wrist to the origin, rotates in the image plane so the
  wrist → middle-finger knuckle points the same way, scales by that length,
  and keeps the original angle as sin/cos.
- **3D:** also rotates in depth so the palm faces the camera.

Both give 65 features. Each saved model records which normaliser it was
trained with.

## Project layout

```text
datacollection/
  collect.py          capture letter images, or motion clips (--mode clip)
  checkclips.py       summarise, replay and overlay recorded clips
  replay.py           frame-by-frame review and letter labelling of clips
  README.md           full guide to collecting, checking and labelling
processing/
  landmarkprocessing.py   MediaPipe wrapper (Landmarker), image and video mode
  landmarknormaliser.py   Normaliser: 2D / 3D landmark normalisation
  landmarkclassifier.py   train, evaluate and batch-test the static classifiers
  hand_landmarker.task    MediaPipe hand model
livetesting/
  livestatictest.py   live webcam letter predictions
models/               trained classifier bundles (.joblib)
dataset/              letter images: dataset/<LETTER>/00001.jpg   (not in git)
dataset_dynamic/      motion clips: 00001.npz/.mp4/.segments.csv  (not in git)
results/              evaluation reports, confusion matrices, predictions
```

## Setup (Windows PowerShell)

From the project root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of
`python` in the commands below.

## Quick start

```powershell
# 1. Collect images of a letter (SPACE saves, Q quits)
python datacollection\collect.py --label A

# 2. Train and evaluate (hold out one capture session, here image IDs 161-200)
python -m processing.landmarkclassifier --normalizer 3d --test-id-range 161-200

# 3. Try it live
python livetesting\livestatictest.py
```

For motion clips:

```powershell
python datacollection\collect.py --mode clip              # record clips
python datacollection\checkclips.py                       # check their quality
python datacollection\replay.py --unlabeled               # label them
```

## Static letters

### Dataset layout

One folder per letter, with numeric, five-digit file names:

```text
dataset/
  A/00001.jpg
  A/00002.jpg
  B/00001.jpg
  ...
```

Use the same ID range for the same capture session across all letters. Then
one session can be held out for evaluation (for example `161-200`), which
avoids near-duplicate images landing in both the training and test sets and
making results look better than they are on new captures.
`collect.py --label <LETTER>` numbers the images this way automatically.

### Train and evaluate

```powershell
python -m processing.landmarkclassifier --test-id-range 161-200
python -m processing.landmarkclassifier --classifier mlp --normalizer 3d --test-id-range 161-200
```

| Option | Choices | Default |
| --- | --- | --- |
| `--classifier` | `svm`, `rf` (random forest), `knn`, `mlp` | `svm` |
| `--normalizer` | `2d`, `3d` | `2d` |
| `--confidence-threshold` | probability needed to accept a letter | `0.60` |

Training extracts landmarks from every image, normalises them, fits the
classifier, and evaluates it on the held-out IDs. Predictions below the
confidence threshold count as `UNCERTAIN`. Tune the threshold on validation
data, not repeatedly on the final test set.

### Current results

Held-out session: image IDs 161–200 (942 test images, 3,798 training images).

| Model | Normaliser | Accuracy (uncertain = wrong) | Accuracy on accepted | Coverage |
| --- | --- | --- | --- | --- |
| SVM | 3D | 86.6% | **97.3%** | 89.1% |
| MLP | 3D | **87.5%** | 94.5% | 92.6% |
| SVM | 2D | 85.9% | 95.1% | 90.3% |
| MLP | 2D | 86.6% | 94.2% | 91.9% |
| KNN | 3D | 81.9% | 87.1% | 94.0% |
| KNN | 2D | 78.6% | 83.9% | 93.6% |
| RF | 3D | 66.2% | 96.6% | 68.6% |
| RF | 2D | 58.6% | 96.5% | 60.7% |

- **Accuracy (uncertain = wrong):** correct predictions out of all test
  images.
- **Accuracy on accepted:** correct out of the predictions that passed the
  confidence threshold.
- **Coverage:** the share of predictions that passed.

A higher accepted accuracy only means something next to its coverage: the
random forests are very precise because they reject a third of the images.
Full reports and confusion matrices are in `results/classifier/`.

### Test a saved model on a folder of images

```powershell
python -m processing.landmarkclassifier --test-dir my_test_batch --classifier svm --normalizer 3d
```

- With letter subfolders (`my_test_batch/A/*.jpg`), it reports accuracy.
- With a flat folder, it gives predictions only.
- `UNDETECTED` means MediaPipe found no hand. `UNCERTAIN` means the
  confidence was below the threshold.
- `--model-path` loads a model from elsewhere, and `--confidence-threshold`
  overrides the one saved with the model.

### Live webcam test

```powershell
python livetesting\livestatictest.py
```

It uses the 3D-normaliser SVM (`models/static_letter_3d_svm.joblib`) on
camera 0. The preview is mirrored and shows how many hands are detected. The
predicted letter is printed in the terminal whenever it changes. Press `Q` to
quit. To use another model or camera, edit `MODEL_FILES` / `cv2.VideoCapture(0)`
at the top of the script.

### Output files

- `models/static_letter[_3d]_<classifier>.joblib`: the trained model,
  its labels, feature format, normaliser and confidence threshold.
- `results/classifier/evaluation[_3d][_<classifier>].txt`: held-out metrics
  and the most common confusions.
- `results/classifier/confusion_matrix[_3d][_<classifier>].csv`: the
  confusion matrix, including an `UNCERTAIN` column.
- `results/classifier/skipped_images[...].txt`: images where no hand was
  found.
- `results/classifier/<test-folder>_predictions.csv`: batch predictions
  from `--test-dir`.

The SVM files have no classifier suffix (`evaluation.txt`, `evaluation_3d_svm.txt`).

### Using the code from Python

`processing` is a package:

```python
from processing import Landmarker, Normaliser
from processing.landmarkclassifier import StaticLetterClassifier, RFClassifier
```

## Motion clips

Clips record hand landmarks over time, for the letters a single frame can't
show (J, Z), double letters, and the transitions between letters. They are
saved together in `dataset_dynamic/` and labelled afterwards.

1. **Record** with `collect.py --mode clip`: SPACE starts a countdown, then a
   1.5 s clip. Clips where the hand is found in under 80% of frames are
   rejected. A matching `.mp4` is saved for review. `--redo 39` re-records a
   specific clip and keeps the old one as a backup in
   `dataset_dynamic_replaced/`.
2. **Check** with `checkclips.py`: a table of frame count, hand detection,
   gaps, handedness changes and amount of motion, plus skeleton replay and
   fingertip-path overlays.
3. **Label** with `replay.py`: the real video and the landmarks side by side,
   frame by frame. Mark where each letter starts and ends. Frames outside
   every segment count as transitions. The static model's suggestions can be
   copied in and corrected. Labels are saved as `<id>.segments.csv` next to
   each clip.

All options and keys are in [datacollection/README.md](datacollection/README.md).
