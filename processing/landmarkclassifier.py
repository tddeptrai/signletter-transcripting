"""Extract hand features, train a letter classifier, and evaluate a held-out session.

Example (only if IDs 81-100 are one separate capture session for every letter):
    python processing/landmarkclassifier.py --test-id-range 81-100

The input features are normalized MediaPipe x/y landmarks (wrist-relative,
rotated using wrist-to-middle-MCP direction, and scaled by that vector's
length), plus the original hand angle in radians (43 values total).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import joblib
import mediapipe as mp
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "dataset"
TASK_PATH = Path(__file__).resolve().parent / "hand_landmarker.task"
OUTPUT_PATH = PROJECT_ROOT / "results" / "classifier"
STATIC_LETTERS = tuple("ABCDEFGHIKLMNOPQRSTUVWXY")
FEATURE_VERSION = "wrist-relative-rotated-scaled-xy-plus-angle-v2"


def parse_id_range(value: str) -> tuple[int, int]:
    """Parse an inclusive image ID range such as ``81-100``."""
    try:
        start_text, end_text = value.split("-", maxsplit=1)
        start, end = int(start_text), int(end_text)
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError("use an inclusive range such as 81-100") from exc
    if start < 1 or end < start:
        raise argparse.ArgumentTypeError("range must satisfy 1 <= start <= end")
    return start, end


class StaticLetterClassifier:
    """Extract normalized landmarks and train/evaluate the static-letter SVM."""

    def __init__(
        self,
        dataset_path: Path = DATASET_PATH,
        task_path: Path = TASK_PATH,
        output_path: Path = OUTPUT_PATH,
        letters: tuple[str, ...] = STATIC_LETTERS,
    ):
        self.dataset_path = Path(dataset_path)
        self.task_path = Path(task_path)
        self.output_path = Path(output_path)
        self.letters = letters
        self.model = None

    @staticmethod
    def normalize_hand(landmarks) -> tuple[np.ndarray, float]:
        """Return 43 features and the original angle relative to the +y axis.

        Landmark 0 is the wrist and landmark 9 is the middle-finger MCP joint.
        Translation, in-plane rotation, and scale are normalized consistently;
        the original angle in radians is retained as the 43rd feature.
        """
        if len(landmarks) != 21:
            raise ValueError(f"expected 21 hand landmarks, got {len(landmarks)}")

        # This classifier uses 2D hand shape only; MediaPipe depth (z) is omitted.
        points = np.asarray([(point.x, point.y) for point in landmarks], dtype=np.float64)
        points -= points[0]

        direction_x, direction_y = points[9, 0], points[9, 1]
        scale = math.hypot(direction_x, direction_y)
        if scale < 1e-8:
            raise ValueError("wrist and middle-finger MCP are too close to normalize")

        # In image coordinates, +y points down. A hand pointing right therefore
        # has a negative angle relative to +y, matching the normalizer convention.
        original_angle = math.atan2(-direction_x, direction_y)
        rotation = -original_angle
        cosine, sine = math.cos(rotation), math.sin(rotation)
        x = points[:, 0].copy()
        y = points[:, 1].copy()
        points[:, 0] = x * cosine - y * sine
        points[:, 1] = x * sine + y * cosine
        points /= scale

        return np.concatenate((points.reshape(-1), np.asarray([original_angle]))), original_angle

    def extract_dataset(self):
        """Extract feature vectors and labels from the class-named folders."""
        if not self.task_path.is_file():
            raise FileNotFoundError(f"MediaPipe task model is missing: {self.task_path}")

        missing_folders = [
            letter for letter in self.letters if not (self.dataset_path / letter).is_dir()
        ]
        if missing_folders:
            raise FileNotFoundError(f"Missing dataset folders: {', '.join(missing_folders)}")

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(self.task_path)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=1,
        )
        landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

        features: list[np.ndarray] = []
        labels: list[str] = []
        sample_ids: list[int] = []
        skipped: list[str] = []
        try:
            for letter in self.letters:
                image_paths = sorted((self.dataset_path / letter).glob("*.jpg"))
                for image_path in image_paths:
                    try:
                        sample_id = int(image_path.stem)
                        image = mp.Image.create_from_file(str(image_path))
                        result = landmarker.detect(image)
                        if not result.hand_landmarks:
                            skipped.append(f"{letter}/{image_path.name}: no hand detected")
                            continue
                        vector, _angle = self.normalize_hand(result.hand_landmarks[0])
                    except (OSError, ValueError, RuntimeError) as exc:
                        skipped.append(f"{letter}/{image_path.name}: {exc}")
                        continue

                    features.append(vector)
                    labels.append(letter)
                    sample_ids.append(sample_id)
        finally:
            landmarker.close()

        if not features:
            raise RuntimeError("No usable hand landmarks were extracted from the dataset")
        return np.vstack(features), np.asarray(labels), np.asarray(sample_ids), skipped

    def train_and_evaluate(self, test_id_range: tuple[int, int]) -> None:
        """Train outside the held-out ID range, evaluate, and save artifacts."""
        x_all, y_all, sample_ids, skipped = self.extract_dataset()
        start_id, end_id = test_id_range
        is_test = (sample_ids >= start_id) & (sample_ids <= end_id)
        x_train, y_train = x_all[~is_test], y_all[~is_test]
        x_test, y_test = x_all[is_test], y_all[is_test]

        absent_train = sorted(set(self.letters) - set(y_train))
        absent_test = sorted(set(self.letters) - set(y_test))
        if absent_train or absent_test:
            details = []
            if absent_train:
                details.append(f"no usable training samples for: {', '.join(absent_train)}")
            if absent_test:
                details.append(f"no usable test samples for: {', '.join(absent_test)}")
            raise RuntimeError("; ".join(details))

        self.model = make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=5.0, gamma="scale", class_weight="balanced"),
        )
        self.model.fit(x_train, y_train)
        predictions = self.model.predict(x_test)

        self.output_path.mkdir(parents=True, exist_ok=True)
        model_path = self.output_path / "static_letter_svm.joblib"
        joblib.dump(
            {
                "classifier": self.model,
                "labels": list(self.letters),
                "feature_version": FEATURE_VERSION,
                "feature_count": int(x_all.shape[1]),
            },
            model_path,
        )

        report = classification_report(
            y_test,
            predictions,
            labels=list(self.letters),
            target_names=list(self.letters),
            zero_division=0,
        )
        matrix = confusion_matrix(y_test, predictions, labels=list(self.letters))
        report_path = self.output_path / "evaluation.txt"
        report_path.write_text(
            "Held-out image ID range: "
            f"{start_id}-{end_id}\n"
            f"Training examples: {len(y_train)}\n"
            f"Test examples: {len(y_test)}\n"
            f"Skipped images: {len(skipped)}\n"
            f"Accuracy: {accuracy_score(y_test, predictions):.4f}\n\n"
            f"Per-letter report:\n{report}\n"
            f"Confusion matrix (rows=true, columns=predicted; order={''.join(self.letters)}):\n"
            f"{matrix}\n",
            encoding="utf-8",
        )
        (self.output_path / "skipped_images.txt").write_text(
            "\n".join(skipped) + ("\n" if skipped else ""),
            encoding="utf-8",
        )

        print(f"Extracted {len(y_train) + len(y_test)} usable images; skipped {len(skipped)}.")
        print(f"Accuracy on held-out IDs {start_id}-{end_id}: {accuracy_score(y_test, predictions):.4f}")
        print(f"Saved model: {model_path}")
        print(f"Saved evaluation: {report_path}")
        if skipped:
            print(f"Skipped-image list: {self.output_path / 'skipped_images.txt'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--test-id-range",
        required=True,
        type=parse_id_range,
        help="inclusive image IDs from one separate capture session, e.g. 81-100",
    )
    args = parser.parse_args()
    classifier = StaticLetterClassifier()
    classifier.train_and_evaluate(args.test_id_range)


if __name__ == "__main__":
    main()
