"""Capture labeled sign-letter data from a webcam.

Static images (default):
    python datacollection/collect.py --label A
    SPACE saves the hand in the on-screen guide box; Q quits.

Motion clips (for J, Z and the NONE class):
    python datacollection/collect.py --mode clip --label J
    SPACE starts a short countdown, then records one clip of hand landmarks;
    D deletes the last saved clip; Q quits.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"
DYNAMIC_DATASET_DIR = ROOT / "dataset_dynamic"
NONE_LABEL = "NONE"

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

GREEN = (40, 220, 40)
RED = (40, 40, 230)
YELLOW = (0, 210, 255)
WHITE = (255, 255, 255)


def next_file_number(folder: Path, suffix: str) -> int:
    """Return the next available numeric file ID with ``suffix`` in a folder."""
    numbers = []
    for path in folder.glob(f"*{suffix}"):
        try:
            numbers.append(int(path.stem))
        except ValueError:
            continue
    return max(numbers, default=0) + 1


def put_text(image, text, origin, color=WHITE, scale=0.7):
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


# --------------------------------------------------------------------------
# Static image mode
# --------------------------------------------------------------------------

def collect_images(camera, label: str) -> int:
    output_dir = DATASET_DIR / label
    output_dir.mkdir(parents=True, exist_ok=True)
    image_number = next_file_number(output_dir, ".jpg")

    print(f"Collecting label {label} into {output_dir}")
    print("Put one hand inside the guide box. SPACE saves a crop; Q quits.")

    while True:
        ok, frame = camera.read()
        if not ok:
            print("Could not read a frame from the camera.")
            return 1

        # Mirror the preview so positioning feels natural.
        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]
        box_size = min(height, width, 320)
        left = (width - box_size) // 2
        top = (height - box_size) // 2
        right, bottom = left + box_size, top + box_size

        preview = frame.copy()
        cv2.rectangle(preview, (left, top), (right, bottom), GREEN, 2)
        count = image_number - 1
        put_text(preview, f"Label: {label}   Saved: {count}", (16, 32), GREEN, 0.8)
        put_text(preview, "SPACE: capture   Q: quit", (16, height - 20), scale=0.65)
        cv2.imshow("Sign letter data collection", preview)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            return 0
        if key == ord(" "):
            crop = frame[top:bottom, left:right]
            path = output_dir / f"{image_number:05d}.jpg"
            if cv2.imwrite(str(path), crop):
                print(f"Saved {path.relative_to(ROOT)}")
                image_number += 1


# --------------------------------------------------------------------------
# Motion clip mode
# --------------------------------------------------------------------------

class ClipRecorder:
    """Accumulate per-frame hand landmarks for one clip."""

    def __init__(self):
        self.landmarks = []        # (21, 3) normalized image coords, or NaN
        self.world_landmarks = []  # (21, 3) metric hand-centred coords, or NaN
        self.present = []
        self.handedness = []
        self.handedness_score = []
        self.timestamps_ms = []
        self.frames = []           # mirrored BGR frames, kept only with --save-video

    def add(self, result, timestamp_ms: int, frame=None):
        if result.hand_landmarks:
            hand = result.hand_landmarks[0]
            world = result.hand_world_landmarks[0]
            category = result.handedness[0][0]
            self.landmarks.append([(p.x, p.y, p.z) for p in hand])
            self.world_landmarks.append([(p.x, p.y, p.z) for p in world])
            self.present.append(True)
            self.handedness.append(category.category_name)
            self.handedness_score.append(category.score)
        else:
            self.landmarks.append(np.full((21, 3), np.nan))
            self.world_landmarks.append(np.full((21, 3), np.nan))
            self.present.append(False)
            self.handedness.append("")
            self.handedness_score.append(np.nan)
        self.timestamps_ms.append(timestamp_ms)
        if frame is not None:
            self.frames.append(frame)

    def __len__(self):
        return len(self.present)

    @property
    def detected_fraction(self) -> float:
        return float(np.mean(self.present)) if self.present else 0.0

    def save(self, path: Path, label: str, clip_id: int, frame_size: tuple[int, int]):
        timestamps = np.asarray(self.timestamps_ms, dtype=np.int64)
        timestamps = timestamps - timestamps[0]
        np.savez_compressed(
            path,
            landmarks=np.asarray(self.landmarks, dtype=np.float32),
            world_landmarks=np.asarray(self.world_landmarks, dtype=np.float32),
            present=np.asarray(self.present, dtype=bool),
            handedness=np.asarray(self.handedness, dtype="<U5"),
            handedness_score=np.asarray(self.handedness_score, dtype=np.float32),
            timestamps_ms=timestamps,
            label=np.asarray(label),
            clip_id=np.asarray(clip_id),
            frame_width=np.asarray(frame_size[0]),
            frame_height=np.asarray(frame_size[1]),
            mirrored=np.asarray(True),
        )

    def save_video(self, path: Path, frame_size: tuple[int, int]):
        if len(self.timestamps_ms) > 1:
            span_s = (self.timestamps_ms[-1] - self.timestamps_ms[0]) / 1000.0
            fps = (len(self.timestamps_ms) - 1) / span_s if span_s > 0 else 30.0
        else:
            fps = 30.0
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, frame_size)
        try:
            for frame in self.frames:
                writer.write(frame)
        finally:
            writer.release()


def draw_hand(image, result):
    height, width = image.shape[:2]
    for hand in result.hand_landmarks:
        points = [(int(p.x * width), int(p.y * height)) for p in hand]
        for start, end in HAND_CONNECTIONS:
            cv2.line(image, points[start], points[end], GREEN, 2)
        for x, y in points:
            cv2.circle(image, (x, y), 4, RED, -1)


def collect_clips(camera, label: str, args) -> int:
    sys.path.insert(0, str(ROOT))
    from processing.landmarkprocessing import Landmarker

    output_dir = DYNAMIC_DATASET_DIR / label
    output_dir.mkdir(parents=True, exist_ok=True)
    clip_number = next_file_number(output_dir, ".npz")
    saved_this_run: list[Path] = []
    message, message_color, message_until = "", WHITE, 0.0

    landmarker = Landmarker(num_hands=1, video=True)
    start = time.perf_counter()
    last_timestamp = -1

    # States: idle -> countdown -> recording -> idle
    state = "idle"
    state_started = 0.0
    recorder: ClipRecorder | None = None
    frame_size = (0, 0)

    print(f"Collecting motion clips for {label} into {output_dir}")
    print(f"SPACE: record a {args.duration:.1f}s clip after a {args.countdown:.1f}s countdown; "
          "D: delete last clip; Q: quit.")

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Could not read a frame from the camera.")
                return 1

            now = time.perf_counter()
            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            frame_size = (width, height)

            # MediaPipe VIDEO mode needs strictly increasing timestamps.
            timestamp_ms = max(int((now - start) * 1000), last_timestamp + 1)
            last_timestamp = timestamp_ms
            result = landmarker.detect_video_frame(frame, timestamp_ms)

            if state == "countdown" and now - state_started >= args.countdown:
                state, state_started = "recording", now
                recorder = ClipRecorder()

            if state == "recording":
                recorder.add(result, timestamp_ms, frame.copy() if args.save_video else None)
                if now - state_started >= args.duration:
                    state = "idle"
                    fraction = recorder.detected_fraction
                    if fraction < args.min_detected:
                        message = (f"Rejected: hand found in {fraction:.0%} of frames "
                                   f"(need {args.min_detected:.0%})")
                        message_color = RED
                        print(message)
                    else:
                        path = output_dir / f"{clip_number:05d}.npz"
                        recorder.save(path, label, clip_number, frame_size)
                        if args.save_video:
                            recorder.save_video(path.with_suffix(".mp4"), frame_size)
                        saved_this_run.append(path)
                        message = (f"Saved {path.name}: {len(recorder)} frames, "
                                   f"hand in {fraction:.0%}")
                        message_color = GREEN
                        print(f"Saved {path.relative_to(ROOT)} ({len(recorder)} frames, "
                              f"hand in {fraction:.0%})")
                        clip_number += 1
                    message_until = now + 2.5
                    recorder = None

            preview = frame.copy()
            draw_hand(preview, result)
            put_text(preview, f"Clip label: {label}   Next ID: {clip_number:05d}", (16, 32), GREEN, 0.8)
            if state == "countdown":
                remaining = args.countdown - (now - state_started)
                put_text(preview, f"Get ready... {remaining:.1f}", (16, 72), YELLOW, 1.0)
            elif state == "recording":
                elapsed = now - state_started
                cv2.circle(preview, (width - 30, 30), 12, RED, -1)
                put_text(preview, f"RECORDING {elapsed:.1f}/{args.duration:.1f}s", (16, 72), RED, 1.0)
                bar = int(width * min(elapsed / args.duration, 1.0))
                cv2.rectangle(preview, (0, height - 8), (bar, height), RED, -1)
            elif now < message_until:
                put_text(preview, message, (16, 72), message_color, 0.7)
            put_text(preview, "SPACE: record   D: delete last   Q: quit", (16, height - 20), scale=0.65)
            cv2.imshow("Sign motion clip collection", preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                return 0
            if key == ord(" ") and state == "idle":
                state, state_started = "countdown", now
            if key == ord("d") and state == "idle":
                if saved_this_run:
                    path = saved_this_run.pop()
                    path.unlink(missing_ok=True)
                    path.with_suffix(".mp4").unlink(missing_ok=True)
                    clip_number = next_file_number(output_dir, ".npz")
                    message = f"Deleted {path.name}"
                    print(f"Deleted {path.relative_to(ROOT)}")
                else:
                    message = "Nothing saved in this run to delete"
                message_color, message_until = YELLOW, now + 2.5
    finally:
        landmarker.close()


def parse_label(parser: argparse.ArgumentParser, raw: str, mode: str) -> str:
    label = raw.strip().upper()
    if mode == "clip" and label == NONE_LABEL:
        return label
    if len(label) != 1 or not label.isalpha():
        allowed = "one letter, such as J, or NONE" if mode == "clip" else "one letter, such as A"
        parser.error(f"--label must be {allowed}")
    return label


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--label", required=True,
                        help="Letter label, e.g. A; in clip mode NONE is also allowed")
    parser.add_argument("--mode", choices=("image", "clip"), default="image",
                        help="image: static photos (default); clip: motion landmark clips")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument("--duration", type=float, default=1.5,
                        help="Clip mode: seconds recorded per clip (default: 1.5)")
    parser.add_argument("--countdown", type=float, default=1.0,
                        help="Clip mode: seconds between SPACE and recording (default: 1.0)")
    parser.add_argument("--min-detected", type=float, default=0.8,
                        help="Clip mode: reject clips where the hand is found in fewer "
                             "than this fraction of frames (default: 0.8)")
    parser.add_argument("--save-video", action="store_true",
                        help="Clip mode: also save the mirrored frames as an .mp4 next to the .npz")
    args = parser.parse_args()

    label = parse_label(parser, args.label, args.mode)
    if args.duration <= 0 or args.countdown < 0:
        parser.error("--duration must be positive and --countdown non-negative")
    if not 0.0 <= args.min_detected <= 1.0:
        parser.error("--min-detected must be between 0 and 1")

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        print(f"Could not open camera {args.camera}. Try another --camera index.")
        return 1

    try:
        if args.mode == "clip":
            return collect_clips(camera, label, args)
        return collect_images(camera, label)
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
