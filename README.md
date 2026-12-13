# Sign Letter Recognition

This project recognizes **static handshapes for ASL letters** from images. It uses MediaPipe Hand Landmarker to find a hand, normalizes the hand landmarks, and feeds the resulting features to a scikit-learn classifier.

The static classifier includes 24 letters. `J` and `Z` are excluded because they require movement and are not included in this image-based model.

## Setup (Windows PowerShell)

From the project root, create and activate the virtual environment, then install the dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use `\.venv\Scripts\python.exe` in place of `python` in the commands below.

## Dataset layout

Put JPG images in one folder per static letter. The image filename must be a numeric ID, padded to five digits:

```text
dataset/
  A/00001.jpg
  A/00002.jpg
  B/00001.jpg
  B/00002.jpg
  ...
  Y/00100.jpg
```

Use the same ID range to represent the same capture session across letters. For example, if IDs `81`–`100` are a separate session, the classifier can hold that range out for evaluation and train on the other IDs. Keeping neighboring or near-duplicate images in both sets can make evaluation look better than performance on new captures.

## Train and evaluate

Run from the project root. For example, train the default SVM and evaluate IDs `81`–`100`:

```powershell
python -m processing.landmarkclassifier --test-id-range 81-100
```

Choose another classifier with `--classifier`:

```powershell
python -m processing.landmarkclassifier --classifier rf --test-id-range 81-100
python -m processing.landmarkclassifier --classifier knn --test-id-range 81-100
python -m processing.landmarkclassifier --classifier mlp --test-id-range 81-100
```

Available choices are `svm` (default), `rf` (Random Forest), `knn` (K-nearest neighbors), and `mlp` (multilayer perceptron). Training extracts hand landmarks from the dataset, normalizes them, fits the chosen classifier, and evaluates it on the held-out image IDs.

The normalizer produces 65 features: 21 wrist-relative, rotated, and scaled x/y/z landmarks (63 values), plus sine and cosine of the original hand angle (2 values). `landmarkprocessing.py` handles MediaPipe image detection; `landmarknormaliser.py` creates the classifier features.

`processing` is an importable Python package. For example, other project code can use its shared classes like this:

```python
from processing import Landmarker, Normaliser
from processing.landmarkclassifier import StaticLetterClassifier, RFClassifier
```

The default confidence threshold is `0.60`. Predictions below it are reported as `UNCERTAIN`. You can set a different threshold, for example:

```powershell
python -m processing.landmarkclassifier --classifier svm --test-id-range 81-100 --confidence-threshold 0.70
```

A higher threshold may improve precision among accepted predictions while reducing coverage. Tune it on validation data, not repeatedly against the final held-out test set.

## Test a saved model on images

For accuracy metrics, arrange a labeled batch in class subfolders:

```text
my_test_batch/
  A/hand_01.jpg
  A/hand_02.jpg
  B/hand_01.jpg
  ...
```

Run the saved SVM (or replace `svm` with `rf`, `knn`, or `mlp`):

```powershell
python -m processing.landmarkclassifier --test-dir my_test_batch --classifier svm
```

The test run uses the model’s saved confidence threshold by default. Override it with `--confidence-threshold`. To use a model file at another location, pass `--model-path`:

```powershell
python -m processing.landmarkclassifier --test-dir my_test_batch --classifier rf --model-path path\to\static_letter_rf.joblib
```

A flat folder of images is also accepted; it produces predictions but cannot calculate accuracy without labels. If MediaPipe cannot find a hand, the prediction is `UNDETECTED`. Low-confidence hand predictions are `UNCERTAIN`.

## Output files

Trained model bundles are written to `models/`:

- `static_letter_svm.joblib`
- `static_letter_rf.joblib`
- `static_letter_knn.joblib`
- `static_letter_mlp.joblib`

Each bundle contains the fitted model, its labels and feature format, and the saved confidence threshold. These are the files to point a live webcam tester at. Training reports and batch prediction CSVs remain in `results/classifier/`:

- `evaluation.txt` for SVM, or `evaluation_<classifier>.txt` for other models — held-out metrics and common confusions.
- `confusion_matrix.csv` for SVM, or `confusion_matrix_<classifier>.csv` for other models — labeled confusion matrix, including the `UNCERTAIN` column.
- `skipped_images.txt` (with a classifier suffix for non-SVM models) — dataset images skipped during landmark extraction.
- `<test-folder-name>_predictions.csv` — batch predictions, confidence scores, and detection status.

The report distinguishes overall accuracy (where `UNCERTAIN` counts as incorrect), accuracy on accepted predictions, and coverage. A precision gain from rejecting uncertain predictions is meaningful only when considered alongside coverage.
