# Building the fingerspelling model in PyTorch

How to write the sequence model yourself. It covers step 6 onwards of
`chicagofswild_guide.md` and assumes step 5 already gives you, per clip, a
feature array of shape `(T, F)` and a `present` array of shape `(T,)`.

The model is **causal**: frame `t` only uses frames `≤ t`. Nothing in it looks
ahead, so it can run live with no delay from the model. Any waiting, like
"hold a letter for N frames before it is final", happens in the decoder.

## Files

The empty files in this folder can take these roles, or you can create new ones:

| File | Contents |
| --- | --- |
| `vocab.py` | the character set and encode/decode |
| `dataset.py` | loading clips, frame targets, padding a batch |
| `model.py` | the Conformer model and the GRU baseline |
| `train.py` | the loss, training loop, CER, checkpoints |
| `live.py` | (later) webcam inference with a rolling buffer |

Install PyTorch first (CPU build):
`.venv\Scripts\python.exe -m pip install torch`

## Step 1: Vocabulary (`vocab.py`)

```python
BLANK = 0
CHARS = " ABCDEFGHIJKLMNOPQRSTUVWXYZ&'.@"      # space, A-Z, &, apostrophe, period, @
CHAR_TO_ID = {c: i + 1 for i, c in enumerate(CHARS)}
ID_TO_CHAR = {i + 1: c for i, c in enumerate(CHARS)}
NUM_CLASSES = len(CHARS) + 1                   # 32: blank + 31 output characters

# Frame tags for the per-frame head
TAG_O, TAG_B, TAG_I = 0, 1, 2                  # transition, onset, inside
IGNORE = -100                                  # "no target here"


def encode(text: str) -> list[int]:
    return [CHAR_TO_ID[c] for c in text.upper()]


def ids_to_text(ids) -> str:
    return "".join(ID_TO_CHAR[i] for i in ids if i != BLANK)
```

The letter head uses its own ids, `A = 0 ... Z = 25` (`ord(c) - ord("A")`),
because it never predicts blank or space.

## Step 2: Frame targets from your segments (`dataset.py`)

Your `.segments.csv` files hold inclusive `[start_frame, end_frame, label]`
rows (the same as `Segments.items` in `replay.py`). Frames that are not in any
segment are transitions. Turn them into two per-frame arrays:

```python
import numpy as np
from vocab import TAG_O, TAG_B, TAG_I, IGNORE

ONSET_DELAY = 3   # frames the causal model gets before it must say "onset"
ONSET_LEN = 2     # how many frames are tagged B


def frame_targets(segments, T):
    """segments: list of (start, end, letter), inclusive. Returns tags, letters."""
    tags = np.full(T, TAG_O, dtype=np.int64)
    letters = np.full(T, IGNORE, dtype=np.int64)
    for start, end, letter in segments:
        tags[start:end + 1] = TAG_I
        letters[start:end + 1] = ord(letter) - ord("A")
        # The first frames of a letter look like the transition into it.
        # A causal model can't know yet, so don't punish it either way.
        first_b = min(start + ONSET_DELAY, end)
        tags[start:first_b] = IGNORE
        letters[start:first_b] = IGNORE
        tags[first_b:min(first_b + ONSET_LEN, end + 1)] = TAG_B
    return tags, letters
```

Why the delay: at the first frame of a segment, the hand has only just reached
the shape. A causal model can't tell yet whether it is a letter or a shape
passing by (the HOC → HC case), so asking for B there teaches it to guess.
Three frames (0.1 s) later it can know.

Chicago clips have no segments: give them `tags` and `letters` full of
`IGNORE`. They only train the CTC head.

## Step 3: Dataset and batching (`dataset.py`)

```python
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from vocab import encode, IGNORE


class ClipDataset(Dataset):
    def __init__(self, items, mean, std, augment=False):
        # items: list of dicts with "features" (T, F), "present" (T,),
        # "label" (str), and optionally "tags"/"letters" (T,)
        self.items, self.mean, self.std, self.augment = items, mean, std, augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        x = (it["features"] - self.mean) / self.std
        present = it["present"].astype(np.float32)
        x[present == 0] = 0.0                       # missing hand: neutral, not garbage
        x = np.concatenate([x, present[:, None]], axis=1).astype(np.float32)
        T = len(x)
        tags = it.get("tags", np.full(T, IGNORE, dtype=np.int64))
        letters = it.get("letters", np.full(T, IGNORE, dtype=np.int64))
        if self.augment:
            x, tags, letters = augment(x, tags, letters)
        return x, encode(it["label"]), tags, letters


def collate(batch):
    xs, targets, tags, letters = zip(*batch)
    return {
        "x": pad_sequence([torch.from_numpy(a) for a in xs], batch_first=True),
        "lengths": torch.tensor([len(a) for a in xs]),
        # CTCLoss accepts all targets concatenated plus their lengths
        "targets": torch.tensor([c for t in targets for c in t]),
        "target_lengths": torch.tensor([len(t) for t in targets]),
        "tags": pad_sequence([torch.as_tensor(t, dtype=torch.long) for t in tags], batch_first=True,
                             padding_value=IGNORE),
        "letters": pad_sequence([torch.as_tensor(t, dtype=torch.long) for t in letters], batch_first=True,
                                padding_value=IGNORE),
    }
```

Padding goes at the **end** of each clip. Because the model is causal, real
frames never see padding (it's in their future), so you need no padding mask
anywhere. The loss ignores padded frames through `lengths` and `IGNORE`.

Drop clips that CTC can't fit before building the dataset:

```python
def ctc_fits(label, T):
    doubles = sum(a == b for a, b in zip(label, label[1:]))
    return T >= len(label) + doubles
```

Augmentation (training only, see the Chicago guide, step 7), for example time
stretch:

```python
def time_stretch(x, tags, letters, factor):
    T = len(x)
    new_T = max(2, round(T * factor))
    src = np.linspace(0, T - 1, new_T)
    x2 = np.stack([np.interp(src, np.arange(T), x[:, j]) for j in range(x.shape[1])], 1)
    nearest = np.round(src).astype(int)               # labels: nearest frame, not interpolated
    return x2.astype(np.float32), tags[nearest], letters[nearest]
```

After stretching, check `ctc_fits` again or keep `factor ≥ 1` for short clips.

## Step 4: The model (`model.py`)

### Causal attention mask

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


def causal_window_mask(T, window, device):
    """(T, T) bool, True = blocked. Frame i sees frames i-window ... i."""
    i = torch.arange(T, device=device)
    dist = i[:, None] - i[None, :]          # query index - key index
    return (dist < 0) | (dist > window)     # future, or too old
```

Every row keeps at least itself, so no row is fully blocked (a fully blocked
row gives NaN).

### Feed-forward module

```python
class FeedForward(nn.Module):
    def __init__(self, d, mult=2, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d * mult), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(d * mult, d), nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)
```

`mult=2` (160 → 320 → 160) instead of the usual 4 keeps the model at about
1.6M parameters, which suits ~5,000 training clips. Try 4 if it underfits.

### Causal convolution module

```python
class CausalConvModule(nn.Module):
    def __init__(self, d, kernel=7, dropout=0.1):
        super().__init__()
        self.kernel = kernel
        self.norm = nn.LayerNorm(d)
        self.pointwise_in = nn.Linear(d, 2 * d)          # followed by GLU → d
        self.depthwise = nn.Conv1d(d, d, kernel, groups=d)
        self.mid_norm = nn.LayerNorm(d)
        self.pointwise_out = nn.Linear(d, d)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):                                # x: (B, T, d)
        y = F.glu(self.pointwise_in(self.norm(x)), dim=-1)
        y = y.transpose(1, 2)                            # (B, d, T) for Conv1d
        y = F.pad(y, (self.kernel - 1, 0))               # pad the past only: causal
        y = self.depthwise(y).transpose(1, 2)            # back to (B, T, d)
        y = self.pointwise_out(F.silu(self.mid_norm(y)))
        return self.dropout(y)
```

The original Conformer uses BatchNorm here. Use **LayerNorm** instead: batch
statistics would mix in padded frames, and live you run one clip at a time.

### Encoder block

```python
class ConformerBlock(nn.Module):
    def __init__(self, d, heads, kernel, ff_mult, dropout):
        super().__init__()
        self.ff1 = FeedForward(d, ff_mult, dropout)
        self.attn_norm = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.attn_dropout = nn.Dropout(dropout)
        self.conv = CausalConvModule(d, kernel, dropout)
        self.ff2 = FeedForward(d, ff_mult, dropout)
        self.out_norm = nn.LayerNorm(d)

    def forward(self, x, mask):
        x = x + 0.5 * self.ff1(x)
        h = self.attn_norm(x)
        h, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + self.attn_dropout(h)
        x = x + self.conv(x)
        x = x + 0.5 * self.ff2(x)
        return self.out_norm(x)
```

### Full model

```python
class FingerspellingModel(nn.Module):
    def __init__(self, in_dim, d=160, blocks=4, heads=4, kernel=7, window=60,
                 ff_mult=2, dropout=0.1, num_classes=32):
        super().__init__()
        self.window = window
        self.input = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, d),
                                   nn.Dropout(dropout))
        self.pre_conv = CausalConvModule(d, kernel, dropout)
        self.blocks = nn.ModuleList(
            ConformerBlock(d, heads, kernel, ff_mult, dropout) for _ in range(blocks))
        self.ctc_head = nn.Linear(d, num_classes)    # blank + 31 characters
        self.tag_head = nn.Linear(d, 3)              # O, B, I
        self.letter_head = nn.Linear(d, 26)          # A-Z

    def forward(self, x):                            # x: (B, T, in_dim)
        mask = causal_window_mask(x.shape[1], self.window, x.device)
        h = self.input(x)
        h = h + self.pre_conv(h)
        for block in self.blocks:
            h = block(h, mask)
        return self.ctc_head(h), self.tag_head(h), self.letter_head(h)
```

**No positional encoding.** A fixed position like "frame 0" would mean the
start of the clip in training but an arbitrary point in a live stream. Order
comes from the causal convolutions instead. `pre_conv` is there so the first
attention layer already has that order (and the causal mask itself tells the
model which frames are older).

### GRU baseline (same inputs and outputs)

```python
class GRUBaseline(nn.Module):
    def __init__(self, in_dim, hidden=192, layers=2, dropout=0.1, num_classes=32):
        super().__init__()
        self.input = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden))
        self.gru = nn.GRU(hidden, hidden, layers, batch_first=True, dropout=dropout)
        self.ctc_head = nn.Linear(hidden, num_classes)
        self.tag_head = nn.Linear(hidden, 3)
        self.letter_head = nn.Linear(hidden, 26)

    def forward(self, x):
        h, _ = self.gru(self.input(x))   # one direction only = causal
        return self.ctc_head(h), self.tag_head(h), self.letter_head(h)
```

Padding at the end doesn't affect earlier outputs of a one-directional GRU,
so no packing is needed. Train both with the same script; the GRU is the
number the Conformer has to beat.

## Step 5: Check the model before training

Run these with random data. They take seconds and catch most mistakes.

```python
model = FingerspellingModel(in_dim=80).eval()       # eval() turns dropout off
print(sum(p.numel() for p in model.parameters()))  # ~1.6M

x = torch.randn(2, 100, 80)
ctc, tag, letter = model(x)
print(ctc.shape, tag.shape, letter.shape)          # CTC shape is (2,100,32)

# Causality: changing frames 50+ must not change outputs before frame 50
x2 = x.clone()
x2[:, 50:] = torch.randn_like(x2[:, 50:])
assert torch.allclose(model(x)[0][:, :50], model(x2)[0][:, :50], atol=1e-5)
```

If the causality check fails, a convolution is padded on both sides or the
mask is the wrong way round. Run the same check on `GRUBaseline`.

## Step 6: The loss (`train.py`)

```python
from vocab import IGNORE

ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)
tag_loss = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 5.0, 1.0]),  # O, B, I
                               ignore_index=IGNORE)
letter_loss = nn.CrossEntropyLoss(ignore_index=IGNORE)


def compute_loss(model, batch, lam=0.5):
    ctc_logits, tag_logits, letter_logits = model(batch["x"])

    # CTCLoss wants log-probabilities shaped (T, B, C)
    log_probs = ctc_logits.log_softmax(-1).transpose(0, 1)
    loss = ctc_loss(log_probs, batch["targets"], batch["lengths"], batch["target_lengths"])

    # Frame losses only where there are frame labels. A batch of only Chicago
    # clips has none, and CrossEntropyLoss over zero targets returns NaN.
    if (batch["tags"] != IGNORE).any():
        loss = loss + lam * tag_loss(tag_logits.reshape(-1, 3), batch["tags"].reshape(-1))
    if (batch["letters"] != IGNORE).any():
        loss = loss + lam * letter_loss(letter_logits.reshape(-1, 26),
                                        batch["letters"].reshape(-1))
    return loss
```

- `zero_infinity=True`: a clip that CTC can't fit gives an infinite loss;
  this sets it to 0 instead of breaking training. Still filter with
  `ctc_fits`, because a zeroed clip teaches nothing.
- The B weight (×5) is there because onsets are rare: about 2 frames per
  letter against many I and O frames.
- `lam` is how much the frame heads count against CTC. Start at 0.5; if CER
  gets worse when you add your own clips, lower it.

## Step 7: Training loop (`train.py`)

```python
import math
from torch.utils.data import DataLoader

torch.set_num_threads(8)        # CPU training: use your physical core count

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, collate_fn=collate)
dev_loader = DataLoader(dev_ds, batch_size=64, collate_fn=collate)

config = dict(in_dim=train_ds[0][0].shape[1], d=160, blocks=4, heads=4,
              kernel=7, window=60, ff_mult=2, dropout=0.1)
model = FingerspellingModel(**config)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

epochs = 100
total = epochs * len(train_loader)
warm = 5 * len(train_loader)

def lr_factor(step):
    if step < warm:
        return (step + 1) / warm
    return 0.5 * (1 + math.cos(math.pi * (step - warm) / (total - warm)))

sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)

best = float("inf")
for epoch in range(epochs):
    model.train()
    for batch in train_loader:
        loss = compute_loss(model, batch)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    dev_cer = evaluate(model, dev_loader)
    print(f"epoch {epoch}  loss {loss.item():.3f}  dev CER {dev_cer:.3f}")
    if dev_cer < best:
        best = dev_cer
        torch.save({
            "model": model.state_dict(),          # the learned weights
            "model_class": type(model).__name__,  # "FingerspellingModel" or "GRUBaseline"
            "config": config,                     # every argument the model was built with
            "mean": train_ds.mean, "std": train_ds.std,
            "chars": CHARS,                       # the vocabulary the outputs mean
            "epoch": epoch, "dev_cer": dev_cer,
        }, "results/seq_model_best.pt")

    # Every epoch: everything needed to resume training if it stops
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                "sched": sched.state_dict(), "epoch": epoch, "best": best,
                "config": config}, "results/seq_model_last.pt")
```

Save the mean and std **in the checkpoint**: live testing must normalise
with exactly the same numbers.

Resuming after a stop:

```python
ckpt = torch.load("results/seq_model_last.pt", weights_only=False)
model = FingerspellingModel(**ckpt["config"])
model.load_state_dict(ckpt["model"])
opt.load_state_dict(ckpt["opt"])        # create opt and sched as above first
sched.load_state_dict(ckpt["sched"])
start_epoch, best = ckpt["epoch"] + 1, ckpt["best"]
# then: for epoch in range(start_epoch, epochs): ...
```

Clips vary a lot in length (Chicago median 22 frames, max 296). Batches of
similar lengths waste less time on padding; sort by length into buckets and
shuffle the buckets if training is slow.

## Step 8: Decoding and CER (`train.py`)

```python
from vocab import BLANK, ids_to_text


def greedy_decode(ctc_logits, length):
    ids = ctc_logits[:length].argmax(-1).tolist()
    out, prev = [], None
    for i in ids:
        if i != prev and i != BLANK:
            out.append(i)
        prev = i
    return ids_to_text(out)


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    errors = chars = 0
    for batch in loader:
        ctc_logits, _, _ = model(batch["x"])
        start = 0
        for b, length in enumerate(batch["lengths"].tolist()):
            n = batch["target_lengths"][b].item()
            truth = ids_to_text(batch["targets"][start:start + n].tolist())
            start += n
            pred = greedy_decode(ctc_logits[b], length)
            errors += edit_distance(pred, truth)
            chars += len(truth)
    return errors / chars
```

Note the merge rule: `prev` is updated on every frame, including blanks. That
is what lets "A blank A" decode as AA while "A A A" decodes as A.

## Step 9: Debug by overfitting first

Before the full training run:

1. Take **20 clips**, turn off dropout and augmentation, train on just those.
2. Loss should fall close to 0 and `greedy_decode` should spell all 20
   exactly within a few hundred steps.

If it can't memorise 20 clips, something is broken (labels misaligned with
features, wrong `transpose` before CTC, features not normalised, the length
check failing). Fix that before training on everything. This one step saves
the most time.

Then train in this order:

1. GRU baseline, CTC only, on Chicago. Write down its dev CER.
2. Conformer, CTC only, on Chicago. It should beat the GRU.
3. Add your own clips with the frame heads (`lam = 0.5`), fine-tuning from
   step 2 at a lower learning rate (~3e-4).

## Step 10: Running it live (`live.py`)

The simplest correct approach: keep a rolling buffer of recent feature frames
and run the whole buffer through the model on each new frame, using only the
**last** frame's outputs.

```python
from collections import deque

ckpt = torch.load("results/seq_model_best.pt", weights_only=False)
model_class = {"FingerspellingModel": FingerspellingModel, "GRUBaseline": GRUBaseline}
model = model_class[ckpt["model_class"]](**ckpt["config"])
model.load_state_dict(ckpt["model"])
model.eval()

BUFFER = 256
buffer = deque(maxlen=BUFFER)

# for each webcam frame:
buffer.append(frame_features)          # normalised with ckpt["mean"], ckpt["std"]
with torch.no_grad():
    x = torch.from_numpy(np.stack(buffer))[None]     # (1, T, F)
    ctc, tag, letter = model(x)
ctc_now, tag_now, letter_now = ctc[0, -1], tag[0, -1], letter[0, -1]
```

Why 256: each block looks back 60 frames, so stacked over 4 blocks plus the
convolutions the last frame can be influenced by up to ~270 frames back.
A buffer at least that long gives exactly what training computed. In
practice anything over ~120 frames gives nearly the same output, because
older frames matter little. A 256-frame pass of this model is a few
milliseconds on the CPU, so recomputing it every frame is fine.

From the per-frame outputs, the decoder in `note.md` decides what to type:

- **CTC stream:** emit a character when the argmax changes to a non-blank
  that differs from the previous argmax (the same merge rule as greedy
  decoding, applied as frames arrive).
- **Frame heads:** an onset (B) starts a grey, tentative letter; it becomes
  final after being held, is removed if the next frames say transition
  (HOC → HC), and is replaced if the letter head changes its mind (I → J).

Start with the CTC stream alone, and add the frame-head rules once the frame
heads are trained on your clips.

## Checkpoints

| Step | Done when |
| --- | --- |
| 1–3 Data | a batch from `collate` has the right shapes; `ctc_fits` filter applied |
| 4–5 Model | shape and causality checks pass for both models |
| 6–7 Loss and loop | loss falls on the 20-clip overfit test; decodes match exactly |
| 8 Evaluation | dev CER printed each epoch; best checkpoint saved with mean/std |
| 9 Training | GRU CER recorded; Conformer beats it; frame heads added |
| 10 Live | last-frame outputs from a rolling buffer feed the `note.md` decoder |

