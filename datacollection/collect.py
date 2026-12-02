"""Capture labeled sign-letter hand images from a webcam.

Run, for example: python datacollection/collect.py --label A
Press SPACE to save the hand in the on-screen guide box; press Q to quit.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"


def next_image_number(folder: Path) -> int:
    """Return the next available numeric image ID in a label folder."""
    numbers = []
    for path in folder.glob("*.jpg"):
        try:
            numbers.append(int(path.stem))
        except ValueError:
            continue
    return max(numbers, default=0) + 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True, help="Letter label, e.g. A")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    args = parser.parse_args()

    label = args.label.strip().upper()
    if len(label) != 1 or not label.isalpha():
        parser.error("--label must be one letter, such as A")

    output_dir = DATASET_DIR / label
    output_dir.mkdir(parents=True, exist_ok=True)
    image_number = next_image_number(output_dir)

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        print(f"Could not open camera {args.camera}. Try another --camera index.")
        return 1

    print(f"Collecting label {label} into {output_dir}")
    print("Put one hand inside the guide box. SPACE saves a crop; Q quits.")

    try:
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
            cv2.rectangle(preview, (left, top), (right, bottom), (40, 220, 40), 2)
            count = image_number - 1
            cv2.putText(preview, f"Label: {label}   Saved: {count}", (16, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 220, 40), 2)
            cv2.putText(preview, "SPACE: capture   Q: quit", (16, height - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.imshow("Sign letter data collection", preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                crop = frame[top:bottom, left:right]
                path = output_dir / f"{image_number:05d}.jpg"
                if cv2.imwrite(str(path), crop):
                    print(f"Saved {path.relative_to(ROOT)}")
                    image_number += 1
    finally:
        camera.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
