# Training a fingerspelling model on ChicagoFSWild

A step-by-step plan to build it yourself. Each step says what to build, what
to check before moving on, and the traps specific to this dataset. See
`note.md` for the failure cases and test cases this model should eventually
pass.

## What you have

- `D:\Projects\test\ChicagoFSWild\ChicagoFSWild\` is already unpacked one
  level: `ChicagoFSWild.csv`, `ChicagoFSWild-Frames.tgz` (14 GB, **frames not
  extracted yet**), `BBox/`, `HandAnnotation.csv`, `README`,
  `annotation_instructions.txt`.
- `chicagofswild\ChicagoFSWild.tgz` inside this project is the same 14 GB
  download, still packed. Keep one copy. If you keep the one in the project,
  add `/chicagofswild/` to `.gitignore` first, so 14 GB never ends up in git.

Facts from the CSV (checked):

| | |
| --- | --- |
| sequences | 7,304 (train 5,455 / dev 981 / test 868) |
| signers | 160, split so test signers are not in train |
| frames per sequence | median 22, mean 28, max 296 |
| letters per label | median 4, max 36 |
| frames per character | **~5.4**: much faster than your own clips |
| characters | a–z and space; 12 uses of `. ' & @` |
| rare letters | j 187, z 107, q 23 (a: 3,699) |
| clips with a double letter | 11% |
| frame sizes | mostly 640×360, also 1280×720, 720×480, 320×240 |

What that means:

- **Labels are per sequence, not per frame.** Annotators marked start/end
  (with some buffer) and typed the letters, so you train with **CTC**.
- **Images, not landmarks.** You must run MediaPipe yourself (step 2).
- **Real YouTube footage:** small, blurry hands at 640×360. Expect MediaPipe
  to miss the hand far more often than on your webcam. Measure it (step 3).
- **Not mirrored**, unlike your clips, and some signers are left-handed.
- **J, Z and Q are rare.** The model will be weak on them unless you add your
  own clips (step 9).
- Every frame is roughly part of fingerspelling, so there is no "not signing"
  class here. That comes from your own NONE/transition data later.

## Step 0: Setup

- No NVIDIA GPU was found on this machine, so training runs on the CPU.
  That's fine: the model is small and the inputs are landmarks, not images.
- Install PyTorch (CPU build) in the venv:
  `.venv\Scripts\python.exe -m pip install torch`
- Disk: 70 GB free on D:. Extracting the frames takes roughly another 14 GB.

## Step 1: Extract the frames

```powershell
mkdir D:\Projects\test\ChicagoFSWild\frames
tar -xzf D:\Projects\test\ChicagoFSWild\ChicagoFSWild\ChicagoFSWild-Frames.tgz -C D:\Projects\test\ChicagoFSWild\frames
```

It takes a while. Afterwards, check that each CSV `filename`
(e.g. `aslized/elsie_stecker_0001`) is a folder of numbered `.jpg` frames, and
that the number of images matches `number_of_frames`. Note what the frames are
called (e.g. `0001.jpg`), because the frame order matters.

## Step 2: Landmark extraction script

Write `sequentialprocessing/extract_chicago.py` that turns each sequence into
an `.npz` in **the same format as `dataset_dynamic/`**, so `checkclips.py`,
`replay.py` and your later code all work on it.

For each CSV row:

1. Read the frames in order.
2. Run `processing.landmarkprocessing.Landmarker` in **VIDEO mode** with
   timestamps of `frame_index * 33` ms (the original timing is unknown; ~30 fps
   is close enough). Create a **new Landmarker for each sequence**, because
   VIDEO mode tracks across frames and sequences are unrelated clips.
3. Use `num_hands=2`: you don't know which hand signs, and the other hand is
   often visible. Save both, then pick the signing hand in step 4.
4. Save the same keys `collect.py` saves (`landmarks`, `world_landmarks`,
   `present`, `handedness`, `timestamps_ms`, ...) plus `label` (=
   `label_proc`), `partition`, `signer`, and `mirrored=False`.

Make it:

- **resumable:** skip sequences whose `.npz` already exists. The full run
  will take hours.
- **parallel:** split the CSV across 4–8 processes (`multiprocessing.Pool`),
  each with its own Landmarker.
- **logged:** print the detection rate per sequence.

Before the full run, test it on ~50 sequences and look at a few in
`replay.py` (frames from step 1 can be turned into an `.mp4` for the left
view, but that's optional).

## Step 3: Check landmark quality (don't skip)

Use `checkclips.py` on the output, or a small script, to get the hand
detection rate per sequence and per frame size.

- If most clips detect the hand in more than ~70% of frames, carry on.
- If detection is poor, mostly on 640×360 and 320×240, the hand is too small
  in the full frame. Fix: crop around the signing hand and run MediaPipe on the
  crop. Find the hand from MediaPipe's own detections on easier frames,
  tracked across the clip, or from the pose model's wrist point. `BBox/`
  only covers a small subset, so it's for checking the cropping, not for
  doing it.
- Drop sequences where detection stays very low (e.g. under 50%). Write down
  how many you dropped per partition.

## Step 4: Clean up and make it consistent with your clips

1. **Signing hand:** when two hands are found, keep the one that moves more
   over the clip (summed fingertip motion), or the one present in more frames.
   Store just that one, as your own clips have one hand.
2. **Mirroring:** your clips are mirrored, Chicago's are not. Flip Chicago's
   x (`x → 1 − x` for image landmarks, `x → −x` for world landmarks), or flip
   yours. Pick one convention and write it down.
3. **Handedness:** make every signer look right-handed (or left), flipping
   left-handed signers. Otherwise J and Z are drawn in mirrored directions.
4. **Short gaps:** linearly interpolate up to ~5 missing frames. Longer gaps
   stay missing, with a mask the model can see. Don't fill them with zeros.
5. **Labels:** uppercase and keep A–Z, space, `&`, apostrophe, period, and
   `@`. The vocabulary has 31 output characters plus the CTC blank = 32 classes.

## Step 5: Features (per frame)

Two streams, concatenated (see `note.md`, pitfall 4):

- **Shape:** your existing `normalize_3dhand` (63 values + any angle
  values). It removes position and rotation, which is right for handshape.
- **Motion:** what the shape stream removes:
  - wrist position relative to the clip's mean wrist position, divided by hand
    size (wrist → middle-finger MCP), so camera distance doesn't matter
  - hand orientation (the rotation the normaliser removed, as sin/cos)
  - velocity: frame-to-frame difference of the wrist and the five fingertips
- **Mask:** 1 if the hand was found (or interpolated), 0 if missing.

Standardise each feature with the training set's mean and standard deviation.
Save these with the model, because live testing must use the same numbers.

## Step 6: Model

Keep it small; there are only ~5,000 training clips.

```
features (T × F)
  → Linear to d = 128–192
  → 3–4 blocks of: temporal Conv1d (kernel 5–7) + transformer layer (4 heads)
  → Linear to 32 classes (blank + 31 output characters)
  → log_softmax → CTC loss (blank = 0)
```

- **Don't downsample time.** Letters take ~5 frames, and CTC needs at least
  one frame per letter plus a blank between double letters. A clip's frame
  count must be ≥ label length + number of double letters. Drop clips that
  fail this check.
- Pad sequences in a batch and pass a padding mask to attention.
  `nn.CTCLoss` takes `input_lengths` / `target_lengths` for the true
  lengths.
- The full PyTorch implementation (causal, no lookahead) is in
  `model_guide.md`. It replaces the positional encoding with causal
  convolutions so the model works on a live stream.

## Step 7: Training

- Use the given **train / dev / test** split (5,455 / 981 / 868 sequences).
  `train.py` restores each sequence's official partition and signer from
  `ChicagoFSWild.csv`; it does not make a random split. Use dev to make
  decisions, and evaluate the official Chicago test partition after selecting
  the checkpoint.
- Your `dataset_dynamic` recordings are a separate challenge set because they
  come from a different recording setup and use your own clip labels. The
  trainer reports their score separately; do not combine that score with the
  ChicagoFSWild test score.
- AdamW, learning rate ~1e-3 with warm-up then cosine decay, weight decay
  ~0.01, batch 32–64, 100+ epochs. Keep the checkpoint with the best dev CER.
- Augmentation (training only):
  - time stretch of 0.8–1.2× (resample the frames)
  - scale and small translation of the whole clip, a small in-plane rotation
    (±10°, not more: J's twist is the signal)
  - Gaussian noise on the landmarks
  - randomly masking a few short stretches of frames (2–4 frames)
- Don't randomly drop single frames, as they may be the bump in a double
  letter.

## Step 8: Evaluation

- **Greedy decoding:** argmax per frame, merge repeats, remove blanks.
- **CER** = edit distance(prediction, label) / label length, over the dev set.
  Report insertions, deletions and substitutions separately.
- Also report the `note.md` metrics: accuracy on labels with double letters,
  J/Z recall, I↔J and D/X↔Z confusions.
- Expect a much higher CER than the Kaggle models (~16%). This is harder
  footage with fewer clips. Compare your model against itself, not against
  them.

## Step 9: Use it on your own data

1. **Fine-tune** on your `dataset_dynamic` clips. The CTC label for a clip is
   its segments' letters in order (`Segments.text()` in `replay.py`).
2. Add the **per-frame head** (B/I/O tags + letter) and train it only on your
   labelled clips, alongside CTC on everything. That's where transitions,
   double-letter onsets and the HOC → HC case are learned.
3. Record the `note.md` test cases as a held-out set and evaluate on them.
4. **Live:** run the causal model on a rolling buffer of recent frames (no
   lookahead) and apply the decoding rules in `note.md`. See
   `model_guide.md`, step 10.

## Order of work and checkpoints

| Step | Done when |
| --- | --- |
| 1 Extract frames | frame counts match the CSV |
| 2 Extract landmarks | 50 test sequences look right in replay/checkclips |
| 3 Quality check | detection rate known; cropping added if needed |
| 4 Clean up | one hand, one mirroring/handedness convention, clean labels |
| 5 Features | feature arrays + saved mean/std |
| 6–7 Train | training loss falls, dev CER improves |
| 8 Evaluate | CER and the per-case metrics on dev |
| 9 Your data | fine-tuned model passes more `note.md` test cases |
