from __future__ import annotations

import csv
from pathlib import Path
from collections.abc import Iterable, Sequence

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

import sys

PROCESSING_DIR = Path(__file__).resolve().parents[1] / "processing"
if str(PROCESSING_DIR) not in sys.path:
    sys.path.insert(0, str(PROCESSING_DIR))
from landmarknormaliser import Normaliser
from vocab import encode

HAND_SCALE_TARGET = 0.25


def load_segments_csv(path: str | Path) -> list[tuple[int, int, str]]:
    """Load inclusive start_frame,end_frame,label rows from a segments CSV."""
    segments: list[tuple[int, int, str]] = []
    with Path(path).open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"start_frame", "end_frame", "label"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"{path} must have CSV columns: start_frame,end_frame,label"
            )
        for row_number, row in enumerate(reader, start=2):
            try:
                start = int(row["start_frame"])
                end = int(row["end_frame"])
                label = row["label"].strip().upper()
            except (AttributeError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid segment row {row_number} in {path}") from exc
            if len(label) != 1 or label not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                raise ValueError(
                    f"Segment label must be one A-Z letter on row {row_number} in {path}"
                )
            if start < 0 or end < start:
                raise ValueError(
                    f"Invalid inclusive frame range {start}:{end} on row {row_number}"
                )
            segments.append((start, end, label))
    return sorted(segments, key=lambda segment: segment[0])


def ctc_fits(target: Sequence[int], frame_count: int) -> bool:
    """Whether a CTC target fits in this many un-downsampled frames."""
    repeated_neighbors = sum(a == b for a, b in zip(target, target[1:]))
    return frame_count >= len(target) + repeated_neighbors


def _extract_features(
    landmarks: np.ndarray, timestamps_ms: np.ndarray, feature_present: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Scale landmarks and rebuild shape, angle, and motion features."""
    scaled = Normaliser.normalize_sequence_scale(
        landmarks, target_distance=HAND_SCALE_TARGET, present=feature_present
    ).astype(np.float32, copy=False)
    frame_count = scaled.shape[0]
    plane_angles = Normaliser.wrist_mcp_plane_angles(scaled, present=feature_present)
    motion = Normaliser.sequence_motion_features(
        scaled, timestamps_ms, present=feature_present
    )
    features = np.concatenate(
        [scaled.reshape(frame_count, 63), plane_angles, motion], axis=1
    )
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    features[~feature_present] = 0.0
    return scaled, features.astype(np.float32, copy=False)


def _time_stretch_sequence(
    landmarks: np.ndarray,
    present: np.ndarray,
    timestamps_ms: np.ndarray,
    factor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample a clip in time while preserving only detected hand frames."""
    points = np.asarray(landmarks, dtype=np.float32)
    mask = np.asarray(present, dtype=np.bool_)
    times = np.asarray(timestamps_ms, dtype=np.float64)
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("time-stretch factor must be positive and finite")
    if len(points) < 2 or abs(factor - 1.0) < 1e-6:
        return points.copy(), mask.copy(), times.astype(np.int64)

    new_count = max(2, int(round(len(points) * factor)))
    positions = np.linspace(0.0, len(points) - 1, new_count)
    stretched = np.full((new_count, 21, 3), np.nan, dtype=np.float32)
    stretched_present = np.zeros(new_count, dtype=np.bool_)
    for new_index, position in enumerate(positions):
        left = int(np.floor(position))
        right = min(left + 1, len(points) - 1)
        fraction = position - left
        left_ok = mask[left] and np.isfinite(points[left]).all()
        right_ok = mask[right] and np.isfinite(points[right]).all()
        if left == right and left_ok:
            stretched[new_index] = points[left]
            stretched_present[new_index] = True
        elif left_ok and right_ok:
            stretched[new_index] = (
                (1.0 - fraction) * points[left] + fraction * points[right]
            )
            stretched_present[new_index] = True

    stretched_times = np.rint(np.linspace(times[0], times[-1], new_count)).astype(np.int64)
    return stretched, stretched_present, stretched_times


def _simulate_missing_span(
    landmarks: np.ndarray,
    present: np.ndarray,
    timestamps_ms: np.ndarray,
    probability: float = 0.35,
    max_gap: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Impute a short interior dropout, then mark those frames as undetected.

    Landmark motion through the gap is linearly interpolated between adjacent
    detected frames. ``feature_present`` remains true for the synthetic frames
    so their interpolated shape and motion are retained; ``present`` is false
    so the model also learns that MediaPipe did not detect those frames.
    """
    points = np.asarray(landmarks, dtype=np.float32).copy()
    model_present = np.asarray(present, dtype=np.bool_).copy()
    feature_present = model_present.copy()
    times = np.asarray(timestamps_ms, dtype=np.float64)
    valid = model_present & np.isfinite(points).all(axis=(1, 2))
    frame_count = len(points)
    candidates: list[tuple[int, int]] = []
    for gap_length in range(1, min(max_gap, frame_count - 2) + 1):
        for start in range(1, frame_count - gap_length):
            end = start + gap_length
            if valid[start - 1] and valid[end] and valid[start:end].all():
                candidates.append((start, end))

    if not candidates or np.random.random() >= probability:
        return points, model_present, feature_present

    start, end = candidates[np.random.randint(len(candidates))]
    left, right = start - 1, end
    elapsed = times[right] - times[left]
    if not np.isfinite(elapsed) or elapsed <= 0:
        elapsed = float(right - left)
        use_frame_positions = True
    else:
        use_frame_positions = False

    for frame_index in range(start, end):
        if use_frame_positions:
            fraction = (frame_index - left) / (right - left)
        else:
            fraction = (times[frame_index] - times[left]) / elapsed
        fraction = float(np.clip(fraction, 0.0, 1.0))
        points[frame_index] = (
            (1.0 - fraction) * points[left] + fraction * points[right]
        )
        model_present[frame_index] = False
        feature_present[frame_index] = True

    return points, model_present, feature_present


def load_dynamic_clip(
    npz_path: str | Path, segments_path: str | Path | None = None
) -> dict[str, object]:
    """Load a dynamic NPZ and its optional ordered clip transcription."""
    npz_path = Path(npz_path)
    if segments_path is None:
        candidate = npz_path.with_suffix(".segments.csv")
        segments_file = candidate if candidate.is_file() else None
    else:
        segments_file = Path(segments_path)
        if not segments_file.is_file():
            raise FileNotFoundError(segments_file)

    with np.load(npz_path, allow_pickle=False) as data:
        required = {"landmarks", "present", "timestamps_ms"}
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"{npz_path} is missing NPZ keys: {sorted(missing)}")
        landmarks = data["landmarks"].astype(np.float32, copy=True)
        present = data["present"].astype(np.bool_, copy=True)
        timestamps_ms = data["timestamps_ms"].astype(np.int64, copy=True)

    if landmarks.ndim != 3 or landmarks.shape[1:] != (21, 3):
        raise ValueError(
            f"{npz_path} landmarks must have shape (T, 21, 3), got {landmarks.shape}"
        )
    frame_count = landmarks.shape[0]
    if present.shape != (frame_count,) or timestamps_ms.shape != (frame_count,):
        raise ValueError(f"{npz_path} per-frame arrays have inconsistent lengths")

    # Shape (69) + motion (30); ClipDataset adds the presence bit as input #100.
    landmarks, features = _extract_features(landmarks, timestamps_ms, present)

    if segments_file is None:
        segments: list[tuple[int, int, str]] = []
        transcription: str | None = None
    else:
        segments = load_segments_csv(segments_file)
        previous_end = -1
        for start, end, _label in segments:
            if end >= frame_count:
                raise ValueError(
                    f"Segment range {start}:{end} exceeds {npz_path} ({frame_count} frames)"
                )
            if start <= previous_end:
                raise ValueError(f"Overlapping segments in {segments_file}")
            previous_end = end
        transcription = "".join(label for _, _, label in segments)

    return {
        "path": npz_path,
        "features": features,
        "landmarks": landmarks,
        "present": present,
        "timestamps_ms": timestamps_ms,
        "segments": segments,
        "transcription": transcription,
    }


def compute_feature_stats(items: Sequence[dict[str, object]]) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-coordinate mean/std over detected training frames only."""
    valid = [
        np.asarray(item["features"], dtype=np.float32)[
            np.asarray(item["present"], dtype=np.bool_)
        ]
        for item in items
    ]
    valid = [array for array in valid if array.shape[0]]
    if not valid:
        raise ValueError("No detected hand frames available for feature statistics")
    values = np.concatenate(valid, axis=0)
    mean = values.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = values.std(axis=0, dtype=np.float64).astype(np.float32)
    std[std < 1e-6] = 1.0
    return mean, std


class ClipDataset(Dataset):
    """CTC dataset with configurable, train-only sequence augmentation."""

    def __init__(
        self,
        items: Iterable[dict[str, object]],
        mean: np.ndarray,
        std: np.ndarray,
        augment: bool = False,
        missing_frame_probability: float = 0.35,
        max_missing_frames: int = 3,
        time_stretch_probability: float = 0.2,
        time_stretch_min: float = 0.9,
        time_stretch_max: float = 1.1,
        landmark_noise_std: float = 0.0015,
    ):
        self.items = [item for item in items if item.get("transcription") is not None]
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.augment = augment
        self.missing_frame_probability = missing_frame_probability
        self.max_missing_frames = max_missing_frames
        self.time_stretch_probability = time_stretch_probability
        self.time_stretch_min = time_stretch_min
        self.time_stretch_max = time_stretch_max
        self.landmark_noise_std = landmark_noise_std
        if not self.items:
            raise ValueError("No clips with segment transcriptions were provided")
        if self.mean.ndim != 1 or self.std.shape != self.mean.shape:
            raise ValueError("mean and std must be one-dimensional arrays of equal shape")
        if np.any(self.std <= 0):
            raise ValueError("All feature standard deviations must be positive")
        for name, probability in (
            ("missing_frame_probability", missing_frame_probability),
            ("time_stretch_probability", time_stretch_probability),
        ):
            if not 0.0 <= probability <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if max_missing_frames < 0:
            raise ValueError("max_missing_frames must be non-negative")
        if time_stretch_min <= 0 or time_stretch_max < time_stretch_min:
            raise ValueError("time-stretch bounds must be positive and ordered")
        if landmark_noise_std < 0:
            raise ValueError("landmark_noise_std must be non-negative")

    def __len__(self) -> int:

        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        item = self.items[index]
        original_features = np.asarray(item["features"], dtype=np.float32)
        features = original_features
        landmarks = np.asarray(item["landmarks"], dtype=np.float32).copy()
        present = np.asarray(item["present"], dtype=np.bool_).copy()
        timestamps_ms = np.asarray(item["timestamps_ms"], dtype=np.int64).copy()
        feature_present = present.copy()
        transcription = str(item["transcription"])
        target_ids = encode(transcription)
        if original_features.ndim != 2 or original_features.shape[0] == 0:
            raise ValueError(f"Clip {item.get('path')} has invalid features shape")
        if present.shape != (original_features.shape[0],) or original_features.shape[1:] != self.mean.shape:
            raise ValueError(f"Clip {item.get('path')} has inconsistent features/present")

        if self.augment:
            if (
                len(landmarks) > 2
                and np.random.random() < self.time_stretch_probability
            ):
                factor = np.random.uniform(self.time_stretch_min, self.time_stretch_max)
                landmarks, present, timestamps_ms = _time_stretch_sequence(
                    landmarks, present, timestamps_ms, float(factor)
                )
                feature_present = present.copy()

            if self.landmark_noise_std > 0:
                valid = present & np.isfinite(landmarks).all(axis=(1, 2))
                if valid.any():
                    landmarks[valid] += np.random.normal(
                        0.0,
                        self.landmark_noise_std,
                        size=landmarks[valid].shape,
                    ).astype(np.float32)

            landmarks, present, feature_present = _simulate_missing_span(
                landmarks,
                present,
                timestamps_ms,
                probability=self.missing_frame_probability,
                max_gap=self.max_missing_frames,
            )
            _landmarks, features = _extract_features(
                landmarks, timestamps_ms, feature_present
            )
            # A speed-up can make a short repeated-letter target impossible for
            # CTC. In that case, keep the unaugmented example for this draw.
            if not ctc_fits(target_ids, features.shape[0]):
                features = original_features
                present = np.asarray(item["present"], dtype=np.bool_).copy()
                feature_present = present.copy()

        x = (features - self.mean) / self.std
        x[~feature_present] = 0.0
        x = np.concatenate([x, present[:, None].astype(np.float32)], axis=1)
        if not ctc_fits(target_ids, features.shape[0]):
            raise ValueError(
                f"CTC target for {item.get('path')} needs more frames than the clip has"
            )
        return (
            torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
            torch.tensor(target_ids, dtype=torch.long),
            transcription,
        )


def collate_clips(
    batch: Sequence[tuple[torch.Tensor, torch.Tensor, str]],
) -> dict[str, object]:
    """Right-pad variable-length clips and pack CTC targets for a batch."""
    if not batch:
        raise ValueError("Cannot collate an empty batch")
    xs, target_sequences, transcriptions = zip(*batch)
    if any(x.ndim != 2 for x in xs):
        raise ValueError("All clip features must have shape (T, F)")
    feature_dims = {int(x.shape[1]) for x in xs}
    if len(feature_dims) != 1:
        raise ValueError("All clips in a batch must have the same feature width")

    return {
        "x": pad_sequence(xs, batch_first=True, padding_value=0.0),
        "input_lengths": torch.tensor([x.shape[0] for x in xs], dtype=torch.long),
        "targets": (
            torch.cat(target_sequences)
            if any(t.numel() for t in target_sequences)
            else torch.empty(0, dtype=torch.long)
        ),
        "target_lengths": torch.tensor(
            [t.numel() for t in target_sequences], dtype=torch.long
        ),
        "transcriptions": tuple(transcriptions),
    }






