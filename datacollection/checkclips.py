"""Check motion clips recorded with ``collect.py --mode clip``.

Summary table of every clip (default):
    python datacollection/checkclips.py
    python datacollection/checkclips.py --label J
    python datacollection/checkclips.py --label J --ids 1-20

Replay clips as an animated hand skeleton:
    python datacollection/checkclips.py --label J --play
    Keys: SPACE pause/resume, N or right arrow next, P or left arrow previous, R replay, Q quit.

Overlay the fingertip paths of many clips on one picture to spot outliers:
    python datacollection/checkclips.py --label Z --overlay

Specific files or folders can be passed instead of --label:
    python datacollection/checkclips.py dataset_dynamic/00003.npz --play
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from collect import (
    DYNAMIC_DATASET_DIR,
    GREEN,
    HAND_CONNECTIONS,
    RED,
    ROOT,
    WHITE,
    YELLOW,
    put_text,
)

# Fingertip whose path best shows each motion sign.
DEFAULT_TIP = {"J": 20, "Z": 8}
LANDMARK_NAMES = {0: "wrist", 4: "thumb tip", 8: "index tip", 12: "middle tip",
                  16: "ring tip", 20: "pinky tip"}
TRAIL_COLOR = (255, 120, 0)
CANVAS_SIZE = (720, 720)  # width, height of the replay / overlay windows


@dataclass
class Clip:
    path: Path
    label: str
    clip_id: int
    landmarks: np.ndarray       # (T, 21, 3), NaN where no hand
    present: np.ndarray         # (T,)
    handedness: np.ndarray      # (T,)
    timestamps_ms: np.ndarray   # (T,)
    frame_size: tuple[int, int]

    @classmethod
    def load(cls, path: Path) -> "Clip":
        with np.load(path) as data:
            return cls(
                path=path,
                label=str(data["label"]),
                clip_id=int(data["clip_id"]),
                landmarks=data["landmarks"].astype(np.float64),
                present=data["present"].astype(bool),
                handedness=data["handedness"],
                timestamps_ms=data["timestamps_ms"].astype(np.int64),
                frame_size=(int(data["frame_width"]), int(data["frame_height"])),
            )

    @property
    def frames(self) -> int:
        return len(self.present)

    @property
    def duration_s(self) -> float:
        return float(self.timestamps_ms[-1]) / 1000.0 if self.frames else 0.0

    @property
    def detected_fraction(self) -> float:
        return float(self.present.mean()) if self.frames else 0.0

    @property
    def longest_gap(self) -> int:
        """Longest run of consecutive frames with no hand detected."""
        longest = run = 0
        for found in self.present:
            run = 0 if found else run + 1
            longest = max(longest, run)
        return longest

    @property
    def hand(self) -> str:
        names = sorted({str(h) for h, p in zip(self.handedness, self.present) if p})
        return "/".join(names) if names else "-"

    def pixels(self) -> np.ndarray:
        """Landmark x/y in pixels, so x and y share one scale. (T, 21, 2)"""
        width, height = self.frame_size
        return self.landmarks[:, :, :2] * np.asarray([width, height])

    def hand_size(self) -> float:
        """Median wrist-to-middle-MCP distance in pixels."""
        points = self.pixels()
        sizes = np.linalg.norm(points[:, 9] - points[:, 0], axis=1)
        sizes = sizes[np.isfinite(sizes)]
        return float(np.median(sizes)) if len(sizes) else float("nan")

    def path_length(self, tip: int) -> float:
        """Distance travelled by one landmark, measured in hand sizes."""
        track = self.pixels()[:, tip]
        track = track[np.isfinite(track).all(axis=1)]
        if len(track) < 2:
            return 0.0
        return float(np.linalg.norm(np.diff(track, axis=0), axis=1).sum() / self.hand_size())


def parse_id_range(value: str) -> tuple[int, int]:
    try:
        if "-" in value:
            low, high = (int(part) for part in value.split("-", 1))
        else:
            low = high = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("use a number or a range such as 1-20") from None
    if low > high:
        raise argparse.ArgumentTypeError("range start must not exceed its end")
    return low, high


def find_clips(args) -> list[Path]:
    if args.paths:
        roots = [Path(p) for p in args.paths]
    else:
        roots = [DYNAMIC_DATASET_DIR]

    files: list[Path] = []
    for root in roots:
        if root.is_file() and root.suffix == ".npz":
            files.append(root)
        elif root.is_dir():
            files.extend(sorted(root.rglob("*.npz")))
        else:
            print(f"Not found or not a .npz file/folder: {root}")

    if args.ids:
        low, high = args.ids
        kept = []
        for path in files:
            try:
                if low <= int(path.stem) <= high:
                    kept.append(path)
            except ValueError:
                continue
        files = kept
    if getattr(args, "label", None):
        # Clips all live in one folder; --label matches the tag stored in each clip.
        wanted = args.label.strip().upper()
        kept = []
        for path in files:
            with np.load(path) as data:
                if str(data["label"]).upper() == wanted:
                    kept.append(path)
        files = kept
    return sorted(files, key=lambda p: (p.parent.name, p.stem))


def tip_for(clip: Clip, args) -> int:
    return args.landmark if args.landmark is not None else DEFAULT_TIP.get(clip.label, 8)


def clip_warnings(clip: Clip, args) -> list[str]:
    warnings = []
    if clip.detected_fraction < 0.9:
        warnings.append("low detection")
    if clip.longest_gap >= 5:
        warnings.append(f"gap {clip.longest_gap}f")
    if "/" in clip.hand:
        warnings.append("hand flips")
    motion = clip.path_length(tip_for(clip, args))
    if clip.label in DEFAULT_TIP and motion < args.min_motion:
        warnings.append("little motion")
    return warnings


def print_summary(clips: list[Clip], args) -> None:
    header = (f"{'label':<6}{'id':>6}{'frames':>8}{'secs':>7}{'hand%':>7}"
              f"{'gap':>5}{'hand':>12}{'motion':>8}  notes")
    print(header)
    print("-" * len(header))
    flagged = 0
    for clip in clips:
        warnings = clip_warnings(clip, args)
        flagged += bool(warnings)
        print(f"{clip.label or '-':<6}{clip.clip_id:>6}{clip.frames:>8}{clip.duration_s:>7.2f}"
              f"{clip.detected_fraction:>7.0%}{clip.longest_gap:>5}{clip.hand:>12}"
              f"{clip.path_length(tip_for(clip, args)):>8.2f}  {', '.join(warnings)}")

    print()
    labels = sorted({clip.label for clip in clips})
    for label in labels:
        group = [clip for clip in clips if clip.label == label]
        motions = [clip.path_length(tip_for(clip, args)) for clip in group]
        print(f"{label or '(no tag)'}: {len(group)} clips, mean {np.mean([c.frames for c in group]):.0f} frames, "
              f"motion median {np.median(motions):.2f} (min {min(motions):.2f}, max {max(motions):.2f})")
    print(f"{flagged} of {len(clips)} clips have notes.")
    print("motion = distance the tracked fingertip travels, in hand lengths "
          "(wrist to middle knuckle).")


def to_canvas(points: np.ndarray, centre: np.ndarray, scale: float) -> np.ndarray:
    """Map pixel coordinates around ``centre`` onto the canvas."""
    width, height = CANVAS_SIZE
    return (points - centre) * scale + np.asarray([width / 2, height / 2])


def fit_view(points: np.ndarray, margin: float = 0.8) -> tuple[np.ndarray, float]:
    """Centre and scale that fit all finite points into the canvas."""
    finite = points.reshape(-1, 2)
    finite = finite[np.isfinite(finite).all(axis=1)]
    if len(finite) == 0:
        return np.zeros(2), 1.0
    low, high = finite.min(axis=0), finite.max(axis=0)
    span = max(float((high - low).max()), 1.0)
    return (low + high) / 2, margin * min(CANVAS_SIZE) / span


def draw_frame(clip: Clip, index: int, tip: int, centre, scale, paused: bool,
               position: str, speed: float):
    width, height = CANVAS_SIZE
    canvas = np.full((height, width, 3), 30, dtype=np.uint8)
    points = to_canvas(clip.pixels(), centre, scale)

    # Fingertip trail up to the current frame.
    trail = [tuple(map(int, p)) for p in points[: index + 1, tip] if np.isfinite(p).all()]
    for start, end in zip(trail, trail[1:]):
        cv2.line(canvas, start, end, TRAIL_COLOR, 2)

    if clip.present[index]:
        joints = [tuple(map(int, p)) for p in points[index]]
        for a, b in HAND_CONNECTIONS:
            cv2.line(canvas, joints[a], joints[b], GREEN, 2)
        for i, joint in enumerate(joints):
            cv2.circle(canvas, joint, 7 if i == tip else 4, TRAIL_COLOR if i == tip else RED, -1)
    else:
        put_text(canvas, "NO HAND DETECTED", (width // 2 - 130, height // 2), RED, 0.9)

    tip_name = LANDMARK_NAMES.get(tip, f"landmark {tip}")
    put_text(canvas, f"{clip.label or '-'}  clip {clip.clip_id:05d}   ({position})", (16, 32), GREEN, 0.8)
    put_text(canvas, f"frame {index + 1}/{clip.frames}   "
                     f"{clip.timestamps_ms[index] / 1000:.2f}s   speed x{speed:g}", (16, 64))
    put_text(canvas, f"trail: {tip_name}   hand in {clip.detected_fraction:.0%} of frames",
             (16, 94), scale=0.6)
    warnings = clip_warnings(clip, play_args)
    if warnings:
        put_text(canvas, "notes: " + ", ".join(warnings), (16, 122), YELLOW, 0.6)
    if paused:
        put_text(canvas, "PAUSED", (width - 120, 32), YELLOW, 0.8)
    put_text(canvas, "SPACE pause  N next  P prev  R replay  Q quit", (16, height - 20), scale=0.6)
    return canvas


play_args = None  # set in main so draw_frame can reuse warning thresholds


def play(clips: list[Clip], args) -> None:
    window = "Clip replay"
    clip_index = 0
    while 0 <= clip_index < len(clips):
        clip = clips[clip_index]
        tip = tip_for(clip, args)
        centre, scale = fit_view(clip.pixels())
        frame_index, paused, step = 0, False, 0
        while True:
            canvas = draw_frame(clip, frame_index, tip, centre, scale, paused,
                                f"{clip_index + 1}/{len(clips)}", args.speed)
            cv2.imshow(window, canvas)

            if paused or frame_index == clip.frames - 1:
                delay = 0 if paused else int(args.end_pause * 1000)
            else:
                gap = clip.timestamps_ms[frame_index + 1] - clip.timestamps_ms[frame_index]
                delay = max(1, int(gap / args.speed))
            key = cv2.waitKeyEx(delay)
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                return
            low = key & 0xFF if key != -1 else -1

            if low in (ord("q"), 27):
                return
            if low == ord(" "):
                paused = not paused
            elif low == ord("r"):
                frame_index, paused = 0, False
            elif low == ord("n") or key in (2555904, 65363):  # right arrow
                step = 1
                break
            elif low == ord("p") or key in (2424832, 65361):  # left arrow
                step = -1
                break
            elif not paused:
                if frame_index < clip.frames - 1:
                    frame_index += 1
                elif key == -1:  # finished and end pause elapsed
                    step = 1 if args.auto_next else 0
                    if step:
                        break
                    frame_index = 0  # loop the same clip
        clip_index = max(0, clip_index + step) if step < 0 else clip_index + step
    cv2.destroyWindow(window)


def overlay(clips: list[Clip], args) -> None:
    """Draw every clip's fingertip path, aligned at its starting point."""
    tracks = []
    for clip in clips:
        track = clip.pixels()[:, tip_for(clip, args)]
        track = track[np.isfinite(track).all(axis=1)]
        if len(track) >= 2:
            # Start at the origin and measure in hand sizes so clips compare fairly.
            tracks.append((clip, (track - track[0]) / clip.hand_size()))
    if not tracks:
        print("No clip has enough detected frames to draw.")
        return

    centre, scale = fit_view(np.concatenate([t for _, t in tracks])[None])
    width, height = CANVAS_SIZE
    canvas = np.full((height, width, 3), 30, dtype=np.uint8)
    rng = np.random.default_rng(0)
    for clip, track in tracks:
        color = tuple(int(c) for c in rng.integers(80, 256, 3))
        points = [tuple(map(int, p)) for p in to_canvas(track, centre, scale)]
        for start, end in zip(points, points[1:]):
            cv2.line(canvas, start, end, color, 2)
        cv2.circle(canvas, points[0], 4, WHITE, -1)
        cv2.circle(canvas, points[-1], 5, color, -1)
        put_text(canvas, str(clip.clip_id), (points[-1][0] + 6, points[-1][1]), color, 0.45)

    labels = ", ".join(sorted({clip.label for clip, _ in tracks}))
    tips = sorted({LANDMARK_NAMES.get(tip_for(c, args), str(tip_for(c, args))) for c, _ in tracks})
    put_text(canvas, f"{labels}: {len(tracks)} clips   path of {', '.join(tips)}", (16, 32), GREEN, 0.7)
    put_text(canvas, "white dot = start, numbered dot = end (clip id)", (16, 62), scale=0.55)
    put_text(canvas, "Press any key to close", (16, height - 20), scale=0.6)

    if args.save:
        out = Path(args.save)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), canvas)
        print(f"Saved overlay to {out}")
    cv2.imshow("Clip overlay", canvas)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main() -> int:
    global play_args
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("paths", nargs="*",
                        help="Clip .npz files or folders (default: all of dataset_dynamic)")
    parser.add_argument("--label", help="Only clips recorded with this tag (collect.py --label), e.g. J, Z or NONE")
    parser.add_argument("--ids", type=parse_id_range, help="Only clip IDs in a range, e.g. 1-20")
    parser.add_argument("--play", action="store_true", help="Replay clips as an animated skeleton")
    parser.add_argument("--overlay", action="store_true",
                        help="Draw all selected clips' fingertip paths on one picture")
    parser.add_argument("--save", metavar="PNG", help="With --overlay: also save the picture here")
    parser.add_argument("--landmark", type=int, choices=range(21), metavar="0-20",
                        help="Landmark to trace (default: pinky tip 20 for J, index tip 8 otherwise)")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="Replay speed, e.g. 0.5 for half speed (default: 1)")
    parser.add_argument("--end-pause", type=float, default=0.8,
                        help="Seconds to hold the last frame before looping (default: 0.8)")
    parser.add_argument("--auto-next", action="store_true",
                        help="With --play: move to the next clip automatically instead of looping")
    parser.add_argument("--min-motion", type=float, default=1.0,
                        help="Flag J/Z clips whose fingertip moves less than this many "
                             "hand lengths (default: 1.0)")
    args = parser.parse_args()
    if args.speed <= 0:
        parser.error("--speed must be positive")
    play_args = args

    files = find_clips(args)
    if not files:
        print("No clips found.")
        return 1

    clips = []
    for path in files:
        try:
            clips.append(Clip.load(path))
        except (OSError, KeyError, ValueError) as error:
            print(f"Could not read {path}: {error}")
    if not clips:
        return 1

    print_summary(clips, args)
    if args.overlay:
        overlay(clips, args)
    if args.play:
        play(clips, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
