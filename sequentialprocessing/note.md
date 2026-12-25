# Sequence model: known pitfalls and test cases

Reminders of the ways live fingerspelling transcription goes wrong, the design
choices meant to handle them, and the test cases to check them. Add to this
whenever a new failure shows up.

## Known pitfalls

### 1. Transition shapes read as letters (insertions)
Moving between two letters, the hand passes through shapes that look like other
letters. Example: going from **H** to **C** the hand curls through an **O**-like
shape for about 9 frames, so a per-frame model spells **HOC** instead of **HC**.

- What tells them apart: a real letter *settles* (the hand slows, the shape holds,
  then it moves on). A passing shape happens while the fingers are still moving.
  Length alone is not enough: the passing O above lasted ~9 frames.
- Handled by: motion features (velocity), a short lookahead, grey tentative
  letters that can be removed, a minimum hold before a letter is final.
- Labelling: leave those frames unlabelled (= transition). Static-model
  suggestions you delete in replay.py are usually exactly these cases.

### 2. J starts as I (and Z starts as D/1)
J begins from the I handshape; until the pinky starts its hook it *is* an I.
Z begins from an index-finger shape that looks like D or 1.

- No model can tell them apart from the first frames. People can't either.
- Handled by: a tentative letter can **change** (I → J), not only be removed,
  so the output is J, never IJ. I and D are finalised only when the hand moves
  on *without* the J/Z motion, not just because they were held.
- Labelling: label J/Z from a few frames before the motion starts. The long
  still start of a clip (holding the start shape after the countdown) is
  ambiguous: mark it as *ignore* (left out of training) rather than J or
  transition. (An ignore label in replay.py is still to be added.)

### 3. Held letters typed repeatedly ("AAAAAA")
The model predicts every frame, but text must only show each letter once.

- Handled by decoding: only a letter's onset produces a character (BIO tags:
  B = onset, I = inside, O = transition). Holding A for 3 or 30 frames gives
  one A.

### 4. Double letters merged ("BOOK" → "BOK")
A double letter is the same shape twice with a small bump or slide between.
Holding a letter longer must never make it double, so the bump is the only
signal.

- Hand-centred normalisation (wrist subtracted, scaled, rotated) removes the
  slide/bump completely. The motion stream (wrist position and velocity
  relative to the clip, hand orientation) must keep it.
- Don't downsample time below the bump: it lasts ~3–6 frames at 30 fps.
- Labelling: two touching segments with the same letter (replay.py keeps them
  separate).

### 5. Look-alike handshapes
Static confusions that the sequence model inherits: A/S/T/E, M/N, G/H, K/P,
U/V/R, D/1, I/J, C/O.

### 6. Hand lost during fast motion
MediaPipe often drops the hand exactly during J, Z and bumps, which is where
the signal is. Interpolate short gaps; don't fill them with zeros.

### 7. Not signing at all
Resting hand, scratching, adjusting the camera, waving: should output nothing.

### 8. Mirroring and handedness
Clips are mirrored. Left-handed signing (or data from another source, e.g. the
Google Kaggle set) must be mirrored/handled consistently, or J/Z directions flip.

### 9. Speed
Slow, careful spelling vs fast, fluent spelling. Fast signers blur letters and
shorten holds; the minimum-hold rule must not drop real letters.

## Decoding rules (current plan)

1. New onset → show the letter in grey (tentative).
2. Same letter held N frames (~4–6) with enough confidence → final (black),
   never typed again.
3. Turns into a transition before that → remove it (HOC → HC).
4. Turns into another letter (I → J, D → Z) → replace it.
5. I and D wait for the hand to move on without J/Z motion before being final.
6. Nothing new is typed until a transition or a new onset.

## Test cases

Record each as clips (several takes, normal and fast speed) and keep them out
of training. "Checks" says which pitfall it covers.

| # | Sign | Expected output | Checks |
| --- | --- | --- | --- |
| 1 | H, C | HC | transition through O (#1) |
| 2 | H, O, C (O held on purpose) | HOC | real O still detected (#1) |
| 3 | A, L | AL | thumb/finger lifting through D/1-like shapes (#1) |
| 4 | C, O, C | COC | C↔O both real (#1, #5) |
| 5 | A, S, E, T | ASET | closed-fist look-alikes (#5) |
| 6 | J alone | J | J start not output as I (#2) |
| 7 | I alone, held still | I | I finalised without J (#2) |
| 8 | I, then J (IJ) | IJ | both letters kept (#2) |
| 9 | J, A, M | JAM | J at the start of a word (#2) |
| 10 | Z alone; D alone | Z; D | Z vs D start (#2) |
| 11 | P, I, Z, Z, A | PIZZA | double motion letter (#2, #4) |
| 12 | J, A, Z, Z | JAZZ | J and a double Z (#2, #4) |
| 13 | A held ~2 s | A | no repeats (#3) |
| 14 | A, A (with a bump) | AA | double letter detected (#4) |
| 15 | L, L (with a slide) | LL | slide version of a double (#4) |
| 16 | B, O, O, K | BOOK | double inside a word (#4) |
| 17 | C, O, F, F, E, E | COFFEE | two doubles in one word (#4) |
| 18 | M, N, M | MNM | M/N (#5) |
| 19 | K, P; G, H | KP; GH | rotation look-alikes (#5) |
| 20 | U, V, R | UVR | U/V/R (#5) |
| 21 | Z drawn fast | Z | hand lost mid-motion (#6) |
| 22 | Resting hand, waving, scratching | (nothing) | no false letters (#7) |
| 23 | Hand enters frame, spells CAT, leaves | CAT | start/end of signing (#7) |
| 24 | H, E, L, L, O slow / fast | HELLO | speed (#4, #9) |
| 25 | Your name, fluently | your name | non-word, no language-model help (#9) |
| 26 | Same words with the other hand | same text | handedness (#8) |

## Metrics to report
Overall character accuracy hides these cases, so also track:

- insertions (letters added, e.g. HOC) and deletions (letters missed) separately
- double-letter accuracy (tests 14–17, 24)
- J/Z recall, and I↔J, D↔Z confusion
- false letters per minute of non-signing (test 22)
- delay from a letter being formed to it turning final
