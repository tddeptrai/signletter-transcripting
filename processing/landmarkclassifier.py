"""Extract hand features, train a letter classifier, and evaluate a held-out session.

Example (only if IDs 81-100 are one separate capture session for every letter):
    python -m processing.landmarkclassifier --test-id-range 81-100

Test a saved model on a batch laid out as test_batch/A/*.jpg, test_batch/B/*.jpg:
    python -m processing.landmarkclassifier --test-dir test_batch

Train alternative classifiers on the same split:
    python -m processing.landmarkclassifier --classifier rf --test-id-range 91-100
    python -m processing.landmarkclassifier --classifier knn --test-id-range 91-100
    python -m processing.landmarkclassifier --classifier mlp --test-id-range 91-100

The input features are normalized MediaPipe x/y/z landmarks (wrist-relative,
rotated in the image plane using wrist-to-middle-MCP direction, and scaled by
that vector's length), plus sine and cosine of the original hand angle
(65 values total).
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import joblib
import mediapipe as mp
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier as SklearnMLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "dataset"
TASK_PATH = Path(__file__).resolve().parent / "hand_landmarker.task"
OUTPUT_PATH = PROJECT_ROOT / "results" / "classifier"
MODEL_PATH = PROJECT_ROOT / "models"
STATIC_LETTERS = tuple("ABCDEFGHIKLMNOPQRSTUVWXY")
FEATURE_VERSIONS = {
    "2d": "wrist-relative-rotated-scaled-xyz-plus-angle-sin-cos-v3",
    "3d": "wrist-relative-3d-canonical-palm-facing-v1",
}
DEFAULT_CONFIDENCE_THRESHOLD = 0.60
UNCERTAIN_LABEL = "UNCERTAIN"
UNDETECTED_LABEL = "UNDETECTED"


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
    """Base class for training and evaluating static-letter classifiers."""

    classifier_name = "svm"

    def __init__(
        self,
        dataset_path: Path = DATASET_PATH,
        task_path: Path = TASK_PATH,
        output_path: Path = OUTPUT_PATH,
        letters: tuple[str, ...] = STATIC_LETTERS,
        normalizer_type: str = "2d",
    ):
        self.dataset_path = Path(dataset_path)
        self.task_path = Path(task_path)
        self.output_path = Path(output_path)
        self.letters = letters
        if normalizer_type not in FEATURE_VERSIONS:
            raise ValueError("normalizer_type must be '2d' or '3d'")
        self.normalizer_type = normalizer_type
        self.model = None

    def build_model(self):
        """Build the default scaled RBF SVM."""
        return make_pipeline(
            StandardScaler(),
            SVC(
                kernel="rbf",
                C=5.0,
                gamma="scale",
                class_weight="balanced",
                probability=True,
            ),
        )

    @staticmethod
    def predict_with_confidence(model, features: np.ndarray, threshold: float):
        """Predict letters above a confidence threshold; abstain below it."""
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("confidence threshold must be between 0 and 1")
        if not hasattr(model, "predict_proba"):
            raise ValueError("this model does not provide probabilities; retrain it first")

        probabilities = model.predict_proba(features)
        class_labels = np.asarray(model.classes_)
        best_indices = probabilities.argmax(axis=1)
        confidence = probabilities[np.arange(len(probabilities)), best_indices]
        best_labels = class_labels[best_indices].astype(str)
        predictions = np.where(confidence >= threshold, best_labels, UNCERTAIN_LABEL)
        return predictions, confidence

    @staticmethod
    def normalize_hand(landmarks) -> tuple[np.ndarray, float]:
        """Return 65 features and the original angle relative to the +y axis.

        Landmark 0 is the wrist and landmark 9 is the middle-finger MCP joint.
        Translation, in-plane rotation, and scale are normalized consistently.
        The normalized x/y/z points contribute 63 values; sine and cosine of
        the original angle contribute the final two values.
        """
        if len(landmarks) != 21:
            raise ValueError(f"expected 21 hand landmarks, got {len(landmarks)}")

        points = np.asarray(
            [(point.x, point.y, point.z) for point in landmarks],
            dtype=np.float64,
        )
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

        angle_features = np.asarray(
            [math.sin(original_angle), math.cos(original_angle)],
            dtype=np.float64,
        )
        return np.concatenate((points.reshape(-1), angle_features)), original_angle

    @staticmethod
    def normalize_3dhand(landmarks) -> tuple[np.ndarray, float]:
        if len(landmarks) != 21:
            raise ValueError(f"expected 21 hand landmarks, got {len(landmarks)}")

        points = np.asarray(
            [(point.x, point.y, point.z) for point in landmarks],
            dtype=np.float64,
        )
        points -= points[0]

        direction_x, direction_y = points[9, 0], points[9, 1]
        scale = float(np.linalg.norm(points[9]))
        if scale < 1e-8:
            raise ValueError("wrist and middle-finger MCP are too close to normalize")

        original_angle = math.atan2(-direction_x, direction_y)
        rotation = -original_angle
        cosine, sine = math.cos(rotation), math.sin(rotation)
        x = points[:, 0].copy()
        y = points[:, 1].copy()
        points[:, 0] = x * cosine - y * sine
        points[:, 1] = x * sine + y * cosine

        direction_y, direction_z = points[9, 1], points[9, 2]
        scale = math.hypot(direction_y, direction_z)
        if scale < 1e-8:
            raise ValueError("wrist and middle-finger MCP are too close to normalize")

        rotation = -math.atan2(direction_z, direction_y)
        c, s = math.cos(rotation), math.sin(rotation)
        y = points[:, 1].copy()
        z = points[:, 2].copy()
        points[:, 1] = y * c - z * s
        points[:, 2] = y * s + z * c
        points /= scale

        long_axis = points[9] - points[0]
        palm_width = points[17] - points[5]
        palm_normal = np.cross(palm_width, long_axis)
        direction_x, direction_z = float(palm_normal[0]), float(palm_normal[2])
        if math.hypot(direction_x, direction_z) < 1e-8:
            raise ValueError("palm normal is too small to determine hand orientation")

        # Rotate the palm normal in XZ onto -Z, MediaPipe's camera-facing side.
        rotation = math.atan2(-direction_x, -direction_z)
        cosine, sine = math.cos(rotation), math.sin(rotation)
        x = points[:, 0].copy()
        z = points[:, 2].copy()
        points[:, 0] = x * cosine - z * sine
        points[:, 2] = x * sine + z * cosine

        angle_features = np.asarray(
            [math.sin(original_angle), math.cos(original_angle)],
            dtype=np.float64,
        )
        features = np.concatenate((points.reshape(-1), angle_features))
        return features, original_angle        

    def normalize_features(self, landmarks) -> tuple[np.ndarray, float]:
        """Apply the normalizer selected for this classifier instance."""
        if self.normalizer_type == "3d":
            return self.normalize_3dhand(landmarks)
        return self.normalize_hand(landmarks)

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
            for letter_index, letter in enumerate(self.letters, start=1):
                print(f"Extracting {letter} ({letter_index}/{len(self.letters)})...", flush=True)
                image_paths = sorted((self.dataset_path / letter).glob("*.jpg"))
                for image_path in image_paths:
                    try:
                        sample_id = int(image_path.stem)
                        image = mp.Image.create_from_file(str(image_path))
                        result = landmarker.detect(image)
                        if not result.hand_landmarks:
                            skipped.append(f"{letter}/{image_path.name}: no hand detected")
                            continue
                        vector, _angle = self.normalize_features(result.hand_landmarks[0])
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

    def train_and_evaluate(
        self,
        test_id_range: tuple[int, int],
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> None:
        """Train outside the held-out ID range, evaluate, and save artifacts."""
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence threshold must be between 0 and 1")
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

        self.model = self.build_model()
        self.model.fit(x_train, y_train)
        predictions, confidence = self.predict_with_confidence(
            self.model,
            x_test,
            confidence_threshold,
        )
        accepted = predictions != UNCERTAIN_LABEL
        coverage = float(np.mean(accepted)) if len(accepted) else 0.0
        overall_accuracy = accuracy_score(y_test, predictions)
        accepted_accuracy = (
            accuracy_score(y_test[accepted], predictions[accepted]) if np.any(accepted) else 0.0
        )
        accepted_precision = (
            precision_score(
                y_test[accepted],
                predictions[accepted],
                labels=list(self.letters),
                average="macro",
                zero_division=0,
            )
            if np.any(accepted)
            else 0.0
        )

        self.output_path.mkdir(parents=True, exist_ok=True)
        MODEL_PATH.mkdir(parents=True, exist_ok=True)
        model_prefix = "_3d" if self.normalizer_type == "3d" else ""
        model_path = MODEL_PATH / f"static_letter{model_prefix}_{self.classifier_name}.joblib"
        joblib.dump(
            {
                "classifier": self.model,
                "labels": list(self.letters),
                "normalizer_type": self.normalizer_type,
                "classifier_name": self.classifier_name,
                "feature_version": FEATURE_VERSIONS[self.normalizer_type],
                "feature_count": int(x_all.shape[1]),
                "confidence_threshold": confidence_threshold,
            },
            model_path,
        )

        if np.any(accepted):
            report = classification_report(
                y_test[accepted],
                predictions[accepted],
                labels=list(self.letters),
                target_names=list(self.letters),
                zero_division=0,
            )
        else:
            report = "No predictions met the confidence threshold."

        predicted_labels = (*self.letters, UNCERTAIN_LABEL)
        row_index = {letter: index for index, letter in enumerate(self.letters)}
        column_index = {letter: index for index, letter in enumerate(predicted_labels)}
        matrix = np.zeros((len(self.letters), len(predicted_labels)), dtype=int)
        for true_label, predicted_label in zip(y_test, predictions):
            matrix[row_index[str(true_label)], column_index[str(predicted_label)]] += 1
        confusion_pairs = sorted(
            (
                (int(matrix[row_index, column_index]), self.letters[row_index], self.letters[column_index])
                for row_index in range(len(self.letters))
                for column_index in range(len(self.letters))
                if row_index != column_index and matrix[row_index, column_index] > 0
            ),
            key=lambda item: (-item[0], item[1], item[2]),
        )
        confusion_lines = [
            f"({supposed}, {predicted}): {count}"
            for count, supposed, predicted in confusion_pairs[:10]
        ] or ["None; all evaluated samples were classified correctly."]

        if self.normalizer_type == "3d":
            report_suffix = f"_3d_{self.classifier_name}"
        else:
            report_suffix = "" if self.classifier_name == "svm" else f"_{self.classifier_name}"
        matrix_csv_path = self.output_path / f"confusion_matrix{report_suffix}.csv"
        with matrix_csv_path.open("w", newline="", encoding="utf-8") as matrix_file:
            writer = csv.writer(matrix_file)
            writer.writerow(["true_label", *predicted_labels])
            for letter, row in zip(self.letters, matrix):
                writer.writerow([letter, *row.tolist()])

        matrix_lines = ["true_label\\predicted_label," + ",".join(predicted_labels)]
        matrix_lines.extend(
            f"{letter}," + ",".join(str(value) for value in row)
            for letter, row in zip(self.letters, matrix)
        )
        report_path = self.output_path / f"evaluation{report_suffix}.txt"
        report_path.write_text(
            "Held-out image ID range: "
            f"{start_id}-{end_id}\n"
            f"Normalizer: {self.normalizer_type}\n"
            f"Training examples: {len(y_train)}\n"
            f"Test examples: {len(y_test)}\n"
            f"Skipped images: {len(skipped)}\n"
            f"Confidence threshold: {confidence_threshold:.2f}\n"
            f"Accepted predictions: {int(np.sum(accepted))}/{len(accepted)}\n"
            f"Coverage: {coverage:.4f}\n"
            f"Accuracy (uncertain counts as incorrect): {overall_accuracy:.4f}\n"
            f"Accuracy on accepted predictions: {accepted_accuracy:.4f}\n"
            f"Macro precision on accepted predictions: {accepted_precision:.4f}\n\n"
            f"Per-letter report (accepted predictions only):\n{report}\n"
            "Confusion matrix (true rows, predicted columns; UNCERTAIN is a reject):\n"
            f"{chr(10).join(matrix_lines)}\n\n"
            "Most common confusions (supposed_char, predicted_char; count):\n"
            f"{chr(10).join(confusion_lines)}\n",
            encoding="utf-8",
        )
        skipped_path = self.output_path / f"skipped_images{report_suffix}.txt"
        skipped_path.write_text(
            "\n".join(skipped) + ("\n" if skipped else ""),
            encoding="utf-8",
        )

        print(f"Extracted {len(y_train) + len(y_test)} usable images; skipped {len(skipped)}.")
        print(
            f"Accuracy on held-out IDs {start_id}-{end_id}: {overall_accuracy:.4f}; "
            f"accepted coverage: {coverage:.4f}; "
            f"accepted macro precision: {accepted_precision:.4f}"
        )
        print(f"Saved model: {model_path}")
        print(f"Saved evaluation: {report_path}")
        print(f"Saved labeled confusion matrix: {matrix_csv_path}")
        if skipped:
            print(f"Skipped-image list: {skipped_path}")

    def test_trained_model(
        self,
        test_path: Path,
        model_path: Path = MODEL_PATH / "static_letter_svm.joblib",
        confidence_threshold: float | None = None,
    ) -> None:
        """Run a saved model over a batch; score it when folder labels are present.

        A labeled batch can use class subfolders (batch/A/image.jpg) or a
        single class folder (batch/A/image.jpg passed as test_path). A flat
        folder produces predictions without accuracy metrics.
        """
        test_path = Path(test_path)
        model_path = Path(model_path)
        if not test_path.is_dir():
            raise NotADirectoryError(f"Test image folder does not exist: {test_path}")
        if not model_path.is_file():
            raise FileNotFoundError(f"Trained model was not found: {model_path}")

        bundle = joblib.load(model_path)
        normalizer_type = bundle.get("normalizer_type", "2d")
        if normalizer_type not in FEATURE_VERSIONS:
            raise ValueError(f"Unknown normalizer in saved model: {normalizer_type}")
        if bundle.get("feature_version") != FEATURE_VERSIONS[normalizer_type]:
            raise ValueError(
                "The saved model uses a different feature format. "
                "Retrain it with the current classifier before testing."
            )
        self.normalizer_type = normalizer_type
        saved_classifier_name = bundle.get("classifier_name", self.classifier_name)
        model = bundle["classifier"]
        expected_feature_count = int(bundle["feature_count"])
        if confidence_threshold is None:
            confidence_threshold = float(
                bundle.get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD)
            )
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence threshold must be between 0 and 1")

        image_paths = sorted(
            path
            for path in test_path.rglob("*")
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if not image_paths:
            raise FileNotFoundError(f"No JPG or PNG images found under: {test_path}")

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(self.task_path)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=1,
        )
        landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        rows: list[dict[str, str]] = []
        scored_labels: list[str] = []
        scored_predictions: list[str] = []

        try:
            for image_path in image_paths:
                relative_path = image_path.relative_to(test_path)
                true_label = None
                if len(relative_path.parts) > 1 and relative_path.parts[0] in self.letters:
                    true_label = relative_path.parts[0]
                elif len(relative_path.parts) == 1 and test_path.name in self.letters:
                    true_label = test_path.name

                try:
                    image = mp.Image.create_from_file(str(image_path))
                    result = landmarker.detect(image)
                    if not result.hand_landmarks:
                        rows.append({
                            "image": str(relative_path),
                            "true_label": true_label or "",
                            "predicted_label": UNDETECTED_LABEL,
                            "confidence": "",
                            "status": "undetected",
                        })
                        if true_label is not None:
                            scored_labels.append(true_label)
                            scored_predictions.append(UNDETECTED_LABEL)
                        continue

                    features, _angle = self.normalize_features(result.hand_landmarks[0])
                    if features.size != expected_feature_count:
                        raise ValueError(
                            f"expected {expected_feature_count} features, got {features.size}"
                        )
                    predictions, confidences = self.predict_with_confidence(
                        model,
                        features.reshape(1, -1),
                        confidence_threshold,
                    )
                    prediction = str(predictions[0])
                    confidence = float(confidences[0])
                    rows.append({
                        "image": str(relative_path),
                        "true_label": true_label or "",
                        "predicted_label": prediction,
                        "confidence": f"{confidence:.6f}",
                        "status": "uncertain" if prediction == UNCERTAIN_LABEL else "predicted",
                    })
                    if true_label is not None:
                        scored_labels.append(true_label)
                        scored_predictions.append(prediction)
                except (OSError, ValueError, RuntimeError) as exc:
                    rows.append({
                        "image": str(relative_path),
                        "true_label": true_label or "",
                        "predicted_label": "",
                        "confidence": "",
                        "status": f"error: {exc}",
                    })
        finally:
            landmarker.close()

        self.output_path.mkdir(parents=True, exist_ok=True)
        prediction_suffix = (
            f"_3d_{saved_classifier_name}"
            if normalizer_type == "3d"
            else ("" if saved_classifier_name == "svm" else f"_{saved_classifier_name}")
        )
        csv_path = self.output_path / f"{test_path.name}_predictions{prediction_suffix}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.DictWriter(
                output_file,
                fieldnames=("image", "true_label", "predicted_label", "confidence", "status"),
            )
            writer.writeheader()
            writer.writerows(rows)

        detected_count = sum(row["status"] in {"predicted", "uncertain"} for row in rows)
        accepted_count = sum(row["status"] == "predicted" for row in rows)
        print(
            f"Processed {len(rows)} images; detected {detected_count}, "
            f"accepted {accepted_count}, threshold {confidence_threshold:.2f}."
        )
        if scored_labels:
            labels_present = [*self.letters, UNCERTAIN_LABEL, UNDETECTED_LABEL]
            report = classification_report(
                scored_labels,
                scored_predictions,
                labels=labels_present,
                target_names=labels_present,
                zero_division=0,
            )
            coverage = sum(
                prediction in self.letters for prediction in scored_predictions
            ) / len(scored_predictions)
            print(f"Accuracy including rejected/undetected: {accuracy_score(scored_labels, scored_predictions):.4f}")
            print(f"Letter-prediction coverage: {coverage:.4f}")
            print(report)
        else:
            print("No letter-folder labels found; predictions were saved without accuracy metrics.")
        print(f"Saved predictions: {csv_path}")


class RFClassifier(StaticLetterClassifier):
    """Random Forest baseline with class-balanced tree weights."""

    classifier_name = "rf"

    def build_model(self):
        return RandomForestClassifier(
            n_estimators=600,
            max_depth=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )


class KNNClassifier(StaticLetterClassifier):
    """Distance-weighted K-nearest-neighbors baseline."""

    classifier_name = "knn"

    def build_model(self):
        return make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=5, weights="distance"),
        )


class LandmarkMLPClassifier(StaticLetterClassifier):
    """Small scaled multilayer perceptron operating directly on hand landmarks."""

    classifier_name = "mlp"

    def build_model(self):
        return make_pipeline(
            StandardScaler(),
            SklearnMLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                solver="adam",
                alpha=0.001,
                learning_rate_init=0.001,
                max_iter=500,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=20,
                random_state=42,
            ),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--test-id-range",
        type=parse_id_range,
        help="inclusive image IDs from one separate capture session, e.g. 81-100",
    )
    mode.add_argument(
        "--test-dir",
        type=Path,
        help="run the saved model on JPG/PNG images in this folder; letter subfolders enable scoring",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="override the saved model path used with --test-dir",
    )
    parser.add_argument(
        "--classifier",
        choices=("svm", "rf", "knn", "mlp"),
        default="svm",
        help="classifier to train, or saved classifier to use with --test-dir",
    )
    parser.add_argument(
        "--normalizer",
        choices=("2d", "3d"),
        default="2d",
        help="landmark normalizer to use; 2d is the default",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=None,
        help=(
            "minimum predicted probability to accept a letter; defaults to 0.60 "
            "for training, or the saved model's threshold for --test-dir"
        ),
    )
    args = parser.parse_args()
    if args.test_dir is not None:
        classifier = StaticLetterClassifier(normalizer_type=args.normalizer)
        normalizer_prefix = "_3d" if args.normalizer == "3d" else ""
        model_path = args.model_path or MODEL_PATH / (
            f"static_letter{normalizer_prefix}_{args.classifier}.joblib"
        )
        classifier.test_trained_model(
            args.test_dir,
            model_path,
            args.confidence_threshold,
        )
    else:
        classifier_classes = {
            "svm": StaticLetterClassifier,
            "rf": RFClassifier,
            "knn": KNNClassifier,
            "mlp": LandmarkMLPClassifier,
        }
        classifier = classifier_classes[args.classifier](normalizer_type=args.normalizer)
        classifier.train_and_evaluate(
            args.test_id_range,
            DEFAULT_CONFIDENCE_THRESHOLD
            if args.confidence_threshold is None
            else args.confidence_threshold,
        )


if __name__ == "__main__":
    main()
