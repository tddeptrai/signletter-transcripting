"""Convert folders of video frames (e.g. ChicagoFSWild) into replay.py clips.

    python datacollection/importframes.py D:/datasets/fswild/ChicagoFSWild-Frames
    python datacollection/importframes.py D:/datasets/fswild/ChicagoFSWild-Frames ^
        --labels D:/datasets/fswild/ChicagoFSWild.csv --limit 50

Every folder that directly holds images (.jpg/.png) is one clip; its frames
are read in filename order. Each clip is mirrored (like collect.py's webcam),
run through MediaPipe in VIDEO mode and saved as 00001.npz, 00002.npz, ... in
the output folder (default dataset_external/<input folder name>), with an .mp4
next to it so replay.py can show the real footage. index.csv maps each new ID
to its source folder and, with --labels, the letters spelled in it.

Open the result with:
    python datacollection/replay.py dataset_external/ChicagoFSWild-Frames
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2

from collect import ROOT, ClipRecorder

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def find_clip_folders(root: Path) -> list[Path]:
    """Folders under ``root`` (itself included) that directly contain images."""
    folders = [root] + sorted(p for p in root.rglob("*") if p.is_dir())
    return [f for f in folders
            if any(p.suffix.lower() in IMAGE_SUFFIXES for p in f.iterdir() if p.is_file())]


def load_labels(path: Path) -> dict[str, str]:
    """Clip folder (relative, '/'-separated) -> spelled text.

    Reads ChicagoFSWild's CSV (columns ``filename`` and ``label_proc``); for
    other CSVs, the first column is the folder and the second the text.
    """
    labels = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
        name_col = header.index("filename") if "filename" in header else 0
        text_col = (header.index("label_proc") if "label_proc" in header
                    else header.index("label") if "label" in header else 1)
        for row in reader:
            if len(row) > max(name_col, text_col):
                labels[row[name_col].strip().replace("\\", "/")] = row[text_col].strip()
    return labels


def label_for(folder: Path, root: Path, labels: dict[str, str]) -> str:
    """Match a clip folder to its CSV entry by its path below ``root`` (or any suffix of it)."""
    parts = folder.relative_to(root).parts or (folder.name,)
    for i in range(len(parts)):
        key = "/".join(parts[i:])
        if key in labels:
            return labels[key]
    return ""


def convert_clip(folder: Path, Landmarker, args) -> ClipRecorder | None:
    frames = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    landmarker = Landmarker(num_hands=1, video=True)  # fresh tracking per clip
    recorder = ClipRecorder()
    try:
        for i, path in enumerate(frames):
            image = cv2.imread(str(path))
            if image is None:
                continue
            if args.mirror:
                image = cv2.flip(image, 1)
            timestamp_ms = int(round(i * 1000 / args.fps))
            result = landmarker.detect_video_frame(image, timestamp_ms)
            recorder.add(result, timestamp_ms, image if args.save_video else None)
    finally:
        landmarker.close()
    return recorder if len(recorder) else None


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="Folder holding one sub-folder of frames per clip")
    parser.add_argument("--out", type=Path,
                        help="Output folder (default: dataset_external/<input folder name>)")
    parser.add_argument("--labels", type=Path,
                        help="CSV of clip folder -> spelled letters (e.g. ChicagoFSWild.csv)")
    parser.add_argument("--fps", type=float, default=30.0,
                        help="Frame rate of the source frames, for timestamps (default: 30)")
    parser.add_argument("--min-detected", type=float, default=0.5,
                        help="Skip clips where the hand is found in fewer than this "
                             "fraction of frames (default: 0.5)")
    parser.add_argument("--limit", type=int, help="Convert at most this many clips (try ~50 first)")
    parser.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=True,
                        help="Mirror frames like collect.py's webcam (default: on)")
    parser.add_argument("--save-video", action=argparse.BooleanOptionalAction, default=True,
                        help="Also save an .mp4 per clip for replay.py (default: on)")
    args = parser.parse_args()

    if not args.input.is_dir():
        parser.error(f"not a folder: {args.input}")
    if args.fps <= 0:
        parser.error("--fps must be positive")
    out_dir = args.out or ROOT / "dataset_external" / args.input.resolve().name
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(ROOT))
    from processing.landmarkprocessing import Landmarker

    labels = load_labels(args.labels) if args.labels else {}
    folders = find_clip_folders(args.input)
    print(f"{len(folders)} clip folder(s) found under {args.input}")

    # Continue numbering after clips already in the output folder, and skip
    # source folders converted in an earlier run.
    index_path = out_dir / "index.csv"
    done, next_id = set(), 1
    if index_path.exists():
        with index_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                done.add(row["source"])
                next_id = max(next_id, int(row["clip_id"]) + 1)
    new_index = not index_path.exists()

    converted = skipped = 0
    with index_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if new_index:
            writer.writerow(["clip_id", "source", "text", "frames", "hand_fraction"])
        for folder in folders:
            if args.limit is not None and converted >= args.limit:
                break
            source = folder.relative_to(args.input).as_posix() or folder.name
            if source in done:
                continue
            recorder = convert_clip(folder, Landmarker, args)
            if recorder is None:
                print(f"  {source}: no readable frames, skipped")
                skipped += 1
                continue
            fraction = recorder.detected_fraction
            if fraction < args.min_detected:
                print(f"  {source}: hand in {fraction:.0%} of frames, skipped")
                skipped += 1
                continue

            text = label_for(folder, args.input, labels) if labels else ""
            height, width = (recorder.frames[0].shape[:2] if recorder.frames
                             else cv2.imread(str(next(p for p in sorted(folder.iterdir())
                                                       if p.suffix.lower() in IMAGE_SUFFIXES))).shape[:2])
            path = out_dir / f"{next_id:05d}.npz"
            # The clip's tag holds the spelled text (replay.py's --label filters on it).
            recorder.save(path, text.upper(), next_id, (width, height))
            if args.save_video:
                recorder.save_video(path.with_suffix(".mp4"), (width, height))
            writer.writerow([next_id, source, text, len(recorder), f"{fraction:.3f}"])
            handle.flush()
            print(f"  {path.name} <- {source}  ({len(recorder)} frames, hand in {fraction:.0%})"
                  + (f"  '{text}'" if text else ""))
            next_id += 1
            converted += 1

    print(f"Done: {converted} converted, {skipped} skipped. Saved in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
