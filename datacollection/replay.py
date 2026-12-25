"""Review motion clips frame by frame and label which letter is signed where.

    python datacollection/replay.py dataset_dynamic/00039.npz
    python datacollection/replay.py --label A
    python datacollection/replay.py --label A --ids 30-60 --unlabeled

If the clip has an .mp4 next to it (collect.py saves one by default), the real
video is shown on the left and the landmarks on the right, frame for frame.

Labels are letter segments: a start frame, an end frame and a letter. Frames
outside every segment count as transition / no sign. Segments are saved next
to the clip as ``00039.segments.csv`` every time you change them.

To label a letter: go to its first frame, press ENTER to set the start mark,
go to its last frame, then press the letter key (A-Z). The static model's
suggested segments are shown under the timeline; TAB copies them in.

With --whole, a letter key labels every frame of the clip instead (BACKSPACE
clears it, TAB uses the static model's most common letter).

Keys (also shown in the window):
    SPACE               play / pause
    LEFT/RIGHT or , .   step one frame         [ ]   step 10 frames
    HOME / END          first / last frame     - =   slower / faster playback
    ENTER               set or clear the start mark
    A-Z                 with a mark: label mark..current frame with that letter
                        without a mark, inside a segment: change its letter
    1 / 2               move the selected segment's start / end to this frame
    BACKSPACE or DEL    delete the selected segment
    TAB                 add the suggested segments (fills unlabelled frames only)
    CTRL+Z or /         undo
    0                   save now (marks a clip with no letters as reviewed)
    < / >  or PGUP/PGDN previous / next clip
    ESC                 quit
Click or drag on the timeline to jump to a frame.
"""

from __future__ import annotations

import argparse
import colorsys
import csv
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from checkclips import Clip, find_clips, parse_id_range
from collect import GREEN, HAND_CONNECTIONS, RED, ROOT, WHITE, YELLOW, put_text

DEFAULT_MODEL = ROOT / "models" / "static_letter_3d_svm.joblib"
VIEW_SIZE = (640, 480)          # each of the two side-by-side views
WINDOW_WIDTH = 2 * VIEW_SIZE[0]
PANEL_HEIGHT = 190
# Holding < or >: key repeats closer together than this count as one hold.
HOLD_GAP_S = 0.25
# After this long held, each repeat skips more clips (more than ~30 clips/s).
HOLD_RAMP_AFTER_S = 0.4
HOLD_MAX_STEP = 25
# The skimmed-to clip is loaded once no < or > repeat came for this long.
HOLD_SETTLE_S = 0.15
GREY = (150, 150, 150)
DARK = (30, 30, 30)

# cv2.waitKeyEx codes for special keys: Windows first, then Linux (GTK).
KEY_LEFT = {2424832, 65361}
KEY_RIGHT = {2555904, 65363}
KEY_HOME = {2359296, 65360}
KEY_END = {2293760, 65367}
KEY_PGUP = {2162688, 65365}
KEY_PGDN = {2228224, 65366}
KEY_DELETE = {3014656, 65535}


def letter_color(label: str) -> tuple[int, int, int]:
    """A stable, distinct BGR colour per letter."""
    index = (ord(label[0]) - ord("A")) % 26 if label else 0
    r, g, b = colorsys.hsv_to_rgb((index * 7 % 26) / 26, 0.65, 0.95)
    return int(b * 255), int(g * 255), int(r * 255)


# --------------------------------------------------------------------------
# Segments
# --------------------------------------------------------------------------

def segments_path(clip_path: Path) -> Path:
    return clip_path.with_name(clip_path.stem + ".segments.csv")


class Segments:
    """Non-overlapping, inclusive [start, end] letter segments of one clip."""

    def __init__(self, frame_count: int, items=None):
        self.frame_count = frame_count
        self.items: list[list] = sorted([list(s) for s in items or []])
        self.history: list[list[list]] = []

    # --- persistence -------------------------------------------------------
    @classmethod
    def load(cls, path: Path, frame_count: int) -> "Segments":
        items = []
        if path.exists():
            with path.open(newline="") as handle:
                for row in csv.DictReader(handle):
                    start, end = int(row["start_frame"]), int(row["end_frame"])
                    start, end = max(0, start), min(frame_count - 1, end)
                    if start <= end and row["label"].strip():
                        items.append([start, end, row["label"].strip().upper()])
        return cls(frame_count, items)

    def save(self, path: Path) -> None:
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["start_frame", "end_frame", "label"])
            writer.writerows(self.items)

    # --- queries -----------------------------------------------------------
    def index_at(self, frame: int) -> int | None:
        for i, (start, end, _) in enumerate(self.items):
            if start <= frame <= end:
                return i
        return None

    def text(self) -> str:
        return "".join(label for _, _, label in self.items)

    # --- edits (each one can be undone) ------------------------------------
    def _remember(self):
        self.history.append([list(s) for s in self.items])
        del self.history[:-200]

    def undo(self) -> bool:
        if not self.history:
            return False
        self.items = self.history.pop()
        return True

    def _clear_range(self, start: int, end: int, skip: int | None = None):
        """Cut [start, end] out of every segment except index ``skip``."""
        kept = []
        for i, (s, e, label) in enumerate(self.items):
            if i == skip or e < start or s > end:
                kept.append([s, e, label])
                continue
            if s < start:
                kept.append([s, start - 1, label])
            if e > end:
                kept.append([end + 1, e, label])
        return kept

    def add(self, start: int, end: int, label: str) -> int:
        """Add a segment, trimming anything it overlaps. Returns its index.

        Overlapping segments with the same letter are merged into it; touching
        but not overlapping ones stay separate, so double letters (LL) work.
        """
        start, end = sorted((start, end))
        start, end = max(0, start), min(self.frame_count - 1, end)
        for s, e, other in self.items:
            if other == label and s <= end and e >= start:
                start, end = min(start, s), max(end, e)
        self._remember()
        self.items = sorted(self._clear_range(start, end) + [[start, end, label]])
        return self.items.index([start, end, label])

    def relabel(self, index: int, label: str):
        self._remember()
        self.items[index][2] = label

    def delete(self, index: int):
        self._remember()
        del self.items[index]

    def move_edge(self, index: int, frame: int, which: str) -> int:
        """Move a segment's start or end to ``frame``; neighbours are trimmed."""
        start, end, label = self.items[index]
        if which == "start":
            start = frame
        else:
            end = frame
        start, end = sorted((start, end))
        self._remember()
        others = self._clear_range(start, end, skip=index)
        others = [s for s in others if s != self.items[index]]
        self.items = sorted(others + [[start, end, label]])
        return self.items.index([start, end, label])

    def set_whole(self, label: str):
        """Label every frame of the clip with one letter."""
        self._remember()
        self.items = [[0, self.frame_count - 1, label]]

    def clear(self):
        self._remember()
        self.items = []

    def fill_from(self, suggestions: list[list]) -> int:
        """Add suggested segments where every frame is still unlabelled."""
        added = [s for s in suggestions
                 if all(self.index_at(f) is None for f in range(s[0], s[1] + 1))]
        if added:
            self._remember()
            self.items = sorted(self.items + [list(s) for s in added])
        return len(added)


# --------------------------------------------------------------------------
# Static-model suggestions
# --------------------------------------------------------------------------

class Suggester:
    """Per-frame static-letter predictions, grouped into suggested segments."""

    def __init__(self, model_path: Path, threshold: float, min_run: int):
        sys.path.insert(0, str(ROOT))
        import joblib
        from processing.landmarkclassifier import FEATURE_VERSIONS, StaticLetterClassifier

        bundle = joblib.load(model_path)
        self.normalizer_type = bundle.get("normalizer_type", "2d")
        if bundle.get("feature_version") != FEATURE_VERSIONS.get(self.normalizer_type):
            raise ValueError("the model uses an old feature format; retrain it first")
        self.model = bundle["classifier"]
        self.normalize = (StaticLetterClassifier.normalize_3dhand
                          if self.normalizer_type == "3d" else StaticLetterClassifier.normalize_hand)
        self.threshold = threshold
        self.min_run = min_run
        self.max_gap = 2
        self.name = model_path.name

    def predict(self, clip: Clip):
        """Return (labels, confidences) per frame; '' where no hand / not usable."""
        labels = np.full(clip.frames, "", dtype=object)
        confidence = np.zeros(clip.frames)
        rows, frames = [], []
        for i, (points, found) in enumerate(zip(clip.landmarks, clip.present)):
            if not found:
                continue
            try:
                features, _ = self.normalize(
                    [SimpleNamespace(x=p[0], y=p[1], z=p[2]) for p in points])
            except ValueError:
                continue
            rows.append(features)
            frames.append(i)
        if rows:
            probabilities = self.model.predict_proba(np.asarray(rows))
            best = probabilities.argmax(axis=1)
            labels[frames] = np.asarray(self.model.classes_)[best].astype(str)
            confidence[frames] = probabilities[np.arange(len(best)), best]
        return labels, confidence

    def segments(self, labels, confidence) -> list[list]:
        """Runs of at least ``min_run`` confident frames with the same letter.

        Runs of one letter split by a blip of at most ``max_gap`` frames are
        joined, so a single misread frame does not cut a held letter in two.
        """
        runs, start = [], None
        for i in range(len(labels) + 1):
            ok = i < len(labels) and labels[i] and confidence[i] >= self.threshold
            if start is not None and (not ok or labels[i] != labels[start]):
                runs.append([start, i - 1, str(labels[start])])
                start = None
            if ok and start is None:
                start = i

        joined: list[list] = []
        for run in runs:
            if joined and joined[-1][2] == run[2] and run[0] - joined[-1][1] - 1 <= self.max_gap:
                joined[-1][1] = run[1]
            else:
                joined.append(run)
        return [run for run in joined if run[1] - run[0] + 1 >= self.min_run]


# --------------------------------------------------------------------------
# Viewer
# --------------------------------------------------------------------------

def load_video_frames(clip: Clip) -> list[np.ndarray] | None:
    """Frames of the clip's .mp4 (saved with collect.py --save-video), if any."""
    path = clip.path.with_suffix(".mp4")
    if not path.exists():
        return None
    capture = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < clip.frames:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.resize(frame, VIEW_SIZE))
    capture.release()
    return frames or None


class Viewer:
    def __init__(self, files: list[Path], args, suggester: Suggester | None):
        self.files = files
        self.args = args
        self.suggester = suggester
        self.window = "Clip replay and labelling"
        self.clip_index = 0
        self.speed = args.speed
        self.whole = getattr(args, "whole", False)
        self.seek_to: int | None = None
        self.dragging = False
        # Holding < / >: skim through clip indices without loading each clip.
        self.skim_target: int | None = None
        self.skim_step = 1
        self.hold_dir = 0
        self.hold_start = 0.0
        self.last_nav = 0.0
        self.last_frame: np.ndarray | None = None

    # --- per-clip state ----------------------------------------------------
    def open_clip(self, index: int):
        self.clip_index = index
        self.clip = Clip.load(self.files[index])
        self.seg_path = segments_path(self.clip.path)
        self.segments = Segments.load(self.seg_path, self.clip.frames)
        self.saved = self.seg_path.exists()
        self.video = load_video_frames(self.clip)
        self.frame = 0
        self.mark: int | None = None
        self.selected: int | None = None
        self.playing = False
        self.message, self.message_color = "", WHITE
        # Fit the whole clip's hand positions into the landmark view.
        points = self.clip.pixels().reshape(-1, 2)
        points = points[np.isfinite(points).all(axis=1)]
        low, high = (points.min(axis=0), points.max(axis=0)) if len(points) else (0, 1)
        span = np.maximum(high - low, 1.0)
        self.centre = (low + high) / 2
        self.scale = 0.8 * min((VIEW_SIZE[0] - 40) / span[0], (VIEW_SIZE[1] - 140) / span[1])
        if self.suggester:
            self.pred_labels, self.pred_conf = self.suggester.predict(self.clip)
            self.suggested = self.suggester.segments(self.pred_labels, self.pred_conf)
        else:
            self.pred_labels, self.pred_conf, self.suggested = None, None, []

    def changed(self, message: str):
        self.segments.save(self.seg_path)
        self.saved = True
        self.say(message + "  (saved)", GREEN)

    def say(self, message: str, color=WHITE):
        self.message, self.message_color = message, color

    # --- drawing -----------------------------------------------------------
    def x_for(self, frame: int) -> float:
        width = WINDOW_WIDTH - 20
        return 10 + width * frame / max(self.clip.frames - 1, 1)

    def frame_for(self, x: float) -> int:
        width = WINDOW_WIDTH - 20
        return int(round(np.clip((x - 10) / width, 0, 1) * (self.clip.frames - 1)))

    def draw_video(self) -> np.ndarray:
        """Left side: the real recorded frame, untouched."""
        i = self.frame
        if self.video is not None and i < len(self.video):
            view = self.video[i].copy()
            put_text(view, "real clip", (12, VIEW_SIZE[1] - 16), WHITE, 0.6)
            return view
        view = np.full((VIEW_SIZE[1], VIEW_SIZE[0], 3), 12, dtype=np.uint8)
        if self.video is None:
            lines = ["NO VIDEO FOR THIS CLIP", "",
                     f"{self.clip.path.with_suffix('.mp4').name} not found.",
                     "Clips recorded with collect.py now save one",
                     "(unless --no-save-video is passed)."]
        else:
            lines = [f"video ended at frame {len(self.video) - 1}"]
        for k, line in enumerate(lines):
            put_text(view, line, (40, 200 + 30 * k), RED if k == 0 else GREY, 0.8 if k == 0 else 0.6)
        return view

    def draw_view(self) -> np.ndarray:
        """Right side: the landmarks, zoomed to fit the hand."""
        clip, i = self.clip, self.frame
        view = np.full((VIEW_SIZE[1], VIEW_SIZE[0], 3), DARK[0], dtype=np.uint8)
        points = ((clip.pixels()[i] - self.centre) * self.scale
                  + [VIEW_SIZE[0] / 2, VIEW_SIZE[1] / 2 + 20])

        if clip.present[i]:
            joints = [tuple(int(v) for v in p) for p in points]
            for a, b in HAND_CONNECTIONS:
                cv2.line(view, joints[a], joints[b], GREEN, 2)
            for joint in joints:
                cv2.circle(view, joint, 4, RED, -1)
        else:
            put_text(view, "NO HAND DETECTED", (VIEW_SIZE[0] // 2 - 130, VIEW_SIZE[1] // 2), RED, 0.9)

        position = f"clip {self.clip_index + 1}/{len(self.files)}"
        name = f"{clip.path.parent.name}/{clip.path.name}"
        put_text(view, f"{name}   ({position})", (12, 28), GREEN, 0.7)
        put_text(view, f"frame {i}/{clip.frames - 1}   {clip.timestamps_ms[i] / 1000:.2f}s"
                       f"   speed x{self.speed:g}{'   PLAYING' if self.playing else ''}",
                 (12, 56), WHITE, 0.6)

        seg = self.segments.index_at(i)
        here = self.segments.items[seg][2] if seg is not None else "-"
        put_text(view, f"{'clip label' if self.whole else 'label here'}: {here}", (12, 84), letter_color(here) if seg is not None else GREY, 0.6)
        if self.pred_labels is not None:
            guess = self.pred_labels[i] or "-"
            put_text(view, f"static model: {guess} ({self.pred_conf[i]:.0%})", (220, 84), GREY, 0.6)
        if self.mark is not None:
            put_text(view, f"START MARK at frame {self.mark}: go to the last frame, press a letter",
                     (12, 112), YELLOW, 0.55)
        status = "saved" if self.saved else "not labelled yet"
        put_text(view, f"segments: {self.segments.text() or '(none)'}   [{status}]",
                 (12, VIEW_SIZE[1] - 16), WHITE, 0.6)
        return view

    def draw_panel(self) -> np.ndarray:
        panel = np.full((PANEL_HEIGHT, WINDOW_WIDTH, 3), 22, dtype=np.uint8)
        n = self.clip.frames
        left, right = int(self.x_for(0)), int(self.x_for(n - 1))

        # Hand-detected strip.
        for f in range(n):
            if not self.clip.present[f]:
                cv2.line(panel, (int(self.x_for(f)), 8), (int(self.x_for(f)), 14), RED, 1)

        def bar(items, top, height, filled):
            cv2.rectangle(panel, (left, top), (right, top + height), (55, 55, 55), 1)
            for k, (start, end, label) in enumerate(items):
                x0 = int(self.x_for(start) - 0.5 * (right - left) / max(n - 1, 1))
                x1 = int(self.x_for(end) + 0.5 * (right - left) / max(n - 1, 1))
                color = letter_color(label)
                if filled:
                    cv2.rectangle(panel, (x0, top), (x1, top + height), color, -1)
                    if k == self.selected:
                        cv2.rectangle(panel, (x0, top - 2), (x1, top + height + 2), WHITE, 2)
                else:
                    cv2.rectangle(panel, (x0, top + 3), (x1, top + height - 3), color, 1)
                if x1 - x0 >= 12:
                    cv2.putText(panel, label, ((x0 + x1) // 2 - 6, top + height // 2 + 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0) if filled else color, 2)

        cv2.putText(panel, "clip label" if self.whole else "labels", (left, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREY, 1)
        bar(self.segments.items, 36, 34, True)
        if self.suggester:
            cv2.putText(panel, "static model per frame (TAB: most common letter)" if self.whole
                        else "static model suggestions (TAB to add)", (left, 88),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREY, 1)
            bar(self.suggested, 94, 24, False)

        if self.mark is not None:
            a, b = sorted((self.mark, self.frame))
            cv2.rectangle(panel, (int(self.x_for(a)), 34), (int(self.x_for(b)), 72), YELLOW, 2)
        x = int(self.x_for(self.frame))
        cv2.line(panel, (x, 20), (x, 124), WHITE, 2)

        help_lines = [
            "SPACE play  ,/. or arrows step  [ ] 10 frames  A-Z label the whole clip  BKSP clear label",
            "TAB use static model's most common letter  CTRL+Z or / undo  0 save  < > clip  ESC quit",
        ] if self.whole else [
            "SPACE play  ,/. or arrows step  [ ] 10 frames  ENTER mark  A-Z label  1/2 move start/end",
            "BKSP delete  TAB add suggestions  CTRL+Z or / undo  0 save  < > clip  ESC quit",
        ]
        for k, line in enumerate(help_lines):
            cv2.putText(panel, line, (8, 150 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.42, GREY, 1)
        if self.message:
            cv2.putText(panel, self.message, (left, 136), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        self.message_color, 1)
        return panel

    def render(self) -> np.ndarray:
        views = np.hstack([self.draw_video(), self.draw_view()])
        cv2.line(views, (VIEW_SIZE[0], 0), (VIEW_SIZE[0], VIEW_SIZE[1]), (90, 90, 90), 2)
        return np.vstack([views, self.draw_panel()])

    # --- input -------------------------------------------------------------
    def on_mouse(self, event, x, y, flags, param):
        if y < VIEW_SIZE[1]:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            self.dragging = True
        elif event == cv2.EVENT_LBUTTONUP:
            self.dragging = False
        if event == cv2.EVENT_LBUTTONDOWN or (event == cv2.EVENT_MOUSEMOVE and self.dragging):
            self.seek_to = self.frame_for(x)

    def go(self, frame: int):
        self.frame = int(np.clip(frame, 0, self.clip.frames - 1))
        inside = self.segments.index_at(self.frame)
        if inside is not None:
            self.selected = inside

    def handle_key(self, key: int) -> str | None:
        """Apply one key press. Returns 'quit', 'next', 'prev' or None."""
        low = key & 0xFF
        char = chr(low) if 32 <= low < 127 and key < 256 else ""
        if key == 27:
            return "quit"
        if key in KEY_PGDN or char == ">":
            return "next"
        if key in KEY_PGUP or char == "<":
            return "prev"
        if char == " ":
            if self.frame >= self.clip.frames - 1:
                self.go(0)
            self.playing = not self.playing
            return None
        self.playing = False
        if key in KEY_LEFT or char == ",":
            self.go(self.frame - 1)
        elif key in KEY_RIGHT or char == ".":
            self.go(self.frame + 1)
        elif char == "[":
            self.go(self.frame - 10)
        elif char == "]":
            self.go(self.frame + 10)
        elif key in KEY_HOME:
            self.go(0)
        elif key in KEY_END:
            self.go(self.clip.frames - 1)
        elif char == "-":
            self.speed = max(0.125, self.speed / 2)
        elif char == "=" or char == "+":
            self.speed = min(4.0, self.speed * 2)
        elif self.whole:
            self.handle_whole_key(key, char)
        elif key in (13, 10):
            if self.mark is None:
                self.mark = self.frame
                self.say(f"Start mark at frame {self.frame}", YELLOW)
            else:
                self.mark = None
                self.say("Start mark cleared")
        elif char.isalpha():
            label = char.upper()
            if self.mark is not None:
                start, end = sorted((self.mark, self.frame))
                self.selected = self.segments.add(start, end, label)
                self.mark = None
                self.changed(f"Labelled frames {start}-{end} as {label}")
            elif (inside := self.segments.index_at(self.frame)) is not None:
                self.segments.relabel(inside, label)
                self.selected = inside
                self.changed(f"Changed segment to {label}")
            else:
                self.say("Press ENTER at the first frame of the letter first", YELLOW)
        elif char in ("1", "2"):
            if self.selected is None or self.selected >= len(self.segments.items):
                self.say("No segment selected: move into one first", YELLOW)
            else:
                which = "start" if char == "1" else "end"
                self.selected = self.segments.move_edge(self.selected, self.frame, which)
                start, end, label = self.segments.items[self.selected]
                self.changed(f"{label} is now frames {start}-{end}")
        elif key == 8 or key in KEY_DELETE:
            if self.selected is None or self.selected >= len(self.segments.items):
                self.say("No segment selected", YELLOW)
            else:
                start, end, label = self.segments.items[self.selected]
                self.segments.delete(self.selected)
                self.selected = None
                self.changed(f"Deleted {label} ({start}-{end})")
        elif key == 9:
            added = self.segments.fill_from(self.suggested)
            if added:
                self.changed(f"Added {added} suggested segment(s)")
            else:
                self.say("No suggestion fits in the unlabelled frames", YELLOW)
        elif key == 26 or char == "/":
            if self.segments.undo():
                self.selected = None
                self.changed("Undone")
            else:
                self.say("Nothing to undo", YELLOW)
        elif char == "0":
            self.changed("Saved")
        return None

    def most_common_prediction(self) -> str | None:
        if self.pred_labels is None:
            return None
        letters = [l for l, c in zip(self.pred_labels, self.pred_conf)
                   if l and c >= self.suggester.threshold]
        if not letters:
            return None
        values, counts = np.unique(letters, return_counts=True)
        return str(values[counts.argmax()])

    def handle_whole_key(self, key: int, char: str):
        """Keys in whole-clip mode: one label for every frame."""
        if char.isalpha():
            label = char.upper()
            self.segments.set_whole(label)
            self.selected = 0
            self.changed(f"Whole clip labelled {label}")
        elif key == 8 or key in KEY_DELETE:
            if self.segments.items:
                self.segments.clear()
                self.selected = None
                self.changed("Label cleared")
            else:
                self.say("Clip has no label", YELLOW)
        elif key == 9:
            label = self.most_common_prediction()
            if label is None:
                self.say("Static model has no confident prediction for this clip", YELLOW)
            else:
                self.segments.set_whole(label)
                self.selected = 0
                self.changed(f"Whole clip labelled {label} (static model)")
        elif key == 26 or char == "/":
            if self.segments.undo():
                self.selected = None
                self.changed("Undone")
            else:
                self.say("Nothing to undo", YELLOW)
        elif char == "0":
            self.changed("Saved")

    # --- clip navigation (tap or hold < / >) --------------------------------
    def navigate(self, direction: int):
        """One < or > key event. A tap loads the next clip at once; while the
        key is held, repeats only move a target index (cheap), with a step that
        grows the longer it is held, and the clip is loaded on release."""
        now = time.monotonic()
        held = direction == self.hold_dir and now - self.last_nav < HOLD_GAP_S
        if not held:
            self.hold_dir, self.hold_start = direction, now
        self.last_nav = now

        held_for = now - self.hold_start
        step = 1
        if held and held_for > HOLD_RAMP_AFTER_S:
            step = min(HOLD_MAX_STEP, 1 + int((held_for - HOLD_RAMP_AFTER_S) * 6))
        current = self.skim_target if self.skim_target is not None else self.clip_index
        target = int(np.clip(current + direction * step, 0, len(self.files) - 1))
        if target == current:
            if self.skim_target is None:
                self.say("No more clips in that direction", YELLOW)
            return
        if held:
            self.skim_target = target
            self.skim_step = step
        else:
            self.open_clip(target)

    def settle_skim(self):
        """Load the skimmed-to clip once the key has been released."""
        if self.skim_target is not None and time.monotonic() - self.last_nav >= HOLD_SETTLE_S:
            target, self.skim_target = self.skim_target, None
            self.open_clip(target)

    def render_skim(self) -> np.ndarray:
        """Cheap frame shown while skimming: no clip is loaded."""
        if self.last_frame is not None:
            image = (self.last_frame * 0.35).astype(np.uint8)
        else:
            image = np.zeros((VIEW_SIZE[1] + PANEL_HEIGHT, WINDOW_WIDTH, 3), np.uint8)
        target, total = self.skim_target, len(self.files)
        path = self.files[target]
        put_text(image, f"clip {target + 1}/{total}", (40, 200), WHITE, 1.6)
        put_text(image, f"{path.parent.name}/{path.name}", (40, 250), GREEN, 0.9)
        put_text(image, f"{'>>' if self.hold_dir > 0 else '<<'}  x{self.skim_step} per repeat"
                        "   (release to open)", (40, 295), GREY, 0.7)
        bar_top = VIEW_SIZE[1] + 40
        cv2.rectangle(image, (10, bar_top), (WINDOW_WIDTH - 10, bar_top + 20), (90, 90, 90), 1)
        x = int(10 + (WINDOW_WIDTH - 20) * target / max(total - 1, 1))
        cv2.line(image, (x, bar_top - 6), (x, bar_top + 26), YELLOW, 3)
        return image

    # --- main loop ---------------------------------------------------------
    def run(self) -> None:
        cv2.namedWindow(self.window)
        cv2.setMouseCallback(self.window, self.on_mouse)
        self.open_clip(0)
        while True:
            self.settle_skim()
            if self.skim_target is not None:
                cv2.imshow(self.window, self.render_skim())
                key = cv2.waitKeyEx(10)
                if cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == -1:
                    continue
                if key == 27:
                    break
                if key in KEY_PGDN or key == ord(">"):
                    self.navigate(1)
                elif key in KEY_PGUP or key == ord("<"):
                    self.navigate(-1)
                else:
                    # Any other key: stop skimming and open the clip right away
                    # (the key itself is dropped so it can't edit the wrong clip).
                    target, self.skim_target = self.skim_target, None
                    self.open_clip(target)
                continue

            if self.seek_to is not None:
                self.playing = False
                self.go(self.seek_to)
                self.seek_to = None
            self.last_frame = self.render()
            cv2.imshow(self.window, self.last_frame)

            if self.playing and self.frame < self.clip.frames - 1:
                gap = self.clip.timestamps_ms[self.frame + 1] - self.clip.timestamps_ms[self.frame]
                delay = max(1, int(gap / self.speed))
            else:
                self.playing = False
                delay = 30
            key = cv2.waitKeyEx(delay)
            if cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == -1:
                if self.playing:
                    self.go(self.frame + 1)
                continue

            action = self.handle_key(key)
            if action == "quit":
                break
            if action in ("next", "prev"):
                self.navigate(1 if action == "next" else -1)
        cv2.destroyAllWindows()


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("paths", nargs="*",
                        help="Clip .npz files or folders (default: all of dataset_dynamic)")
    parser.add_argument("--label", help="Only clips recorded with this tag (collect.py --label), e.g. A, J or NONE")
    parser.add_argument("--ids", type=parse_id_range, help="Only clip IDs in a range, e.g. 1-20")
    parser.add_argument("--unlabeled", action="store_true",
                        help="Only clips that have no .segments.csv yet")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                        help="Static model used for suggestions (default: models/static_letter_3d_svm.joblib)")
    parser.add_argument("--no-suggest", action="store_true", help="Do not run the static model")
    parser.add_argument("--threshold", type=float, default=0.25,
                        help="Minimum static-model confidence for a suggested frame (default: 0.25)")
    parser.add_argument("--min-run", type=int, default=5,
                        help="Shortest suggested segment, in frames (default: 5)")
    parser.add_argument("--whole", action="store_true",
                        help="A letter key labels the whole clip instead of a start..end segment")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed (default: 1)")
    args = parser.parse_args()
    if args.speed <= 0:
        parser.error("--speed must be positive")

    files = find_clips(args)
    if args.unlabeled:
        files = [f for f in files if not segments_path(f).exists()]
    if not files:
        print("No clips found.")
        return 1

    suggester = None
    if not args.no_suggest:
        try:
            suggester = Suggester(args.model, args.threshold, args.min_run)
            print(f"Suggestions from {suggester.name} ({suggester.normalizer_type} normaliser)")
        except (OSError, ValueError, KeyError) as error:
            print(f"Static model not used ({error}); continuing without suggestions.")

    print(f"{len(files)} clip(s). Segments are saved next to each clip as <id>.segments.csv.")
    Viewer(files, args, suggester).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
