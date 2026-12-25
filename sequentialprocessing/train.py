from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import (
    ClipDataset,
    collate_clips,
    compute_feature_stats,
    ctc_fits,
    load_dynamic_clip,
)
from model import FingerspellingModel, GRUBaseline
from vocab import BLANK, CHARS, NUM_CLASSES, encode, ids_to_text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_TYPES = {"conformer": FingerspellingModel, "gru": GRUBaseline}


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance using O(len(b)) memory."""
    row = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        diagonal, row[0] = row[0], i
        for j, char_b in enumerate(b, 1):
            old = row[j]
            row[j] = min(row[j] + 1, row[j - 1] + 1, diagonal + (char_a != char_b))
            diagonal = old
    return row[-1]


def greedy_decode(logits: torch.Tensor, length: int) -> str:
    """Greedy CTC decode one clip's time-major logits (T,C)."""
    frame_ids = logits[:length].argmax(dim=-1).tolist()
    output: list[int] = []
    previous: int | None = None
    for token in frame_ids:
        if token != previous and token != BLANK:
            output.append(token)
        previous = token
    return ids_to_text(output)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_errors = 0
    total_chars = 0
    total_loss = 0.0
    batches = 0
    ctc_loss = nn.CTCLoss(blank=BLANK, zero_infinity=True)
    for batch in loader:
        x = batch["x"].to(device)
        logits = model(x)
        lengths = batch["input_lengths"]
        log_probs = logits.log_softmax(-1).transpose(0, 1).contiguous()
        loss = ctc_loss(
            log_probs,
            batch["targets"].to(device),
            lengths,
            batch["target_lengths"],
        )
        total_loss += float(loss.item())
        batches += 1
        for index, truth in enumerate(batch["transcriptions"]):
            prediction = greedy_decode(logits[index], int(lengths[index]))
            total_errors += edit_distance(prediction, truth)
            total_chars += len(truth)
    cer = total_errors / max(total_chars, 1)
    return cer, total_loss / max(batches, 1)


def load_indexed_chicago(
    index_path: Path, metadata_path: Path
) -> tuple[list[dict[str, object]], dict[str, int]]:
    """Load processed clips and restore ChicagoFSWild's official partitions."""
    if not index_path.is_file():
        raise FileNotFoundError(f"Chicago feature index not found: {index_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"ChicagoFSWild metadata not found: {metadata_path}")

    metadata: dict[str, dict[str, str]] = {}
    official_counts = {"train": 0, "dev": 0, "test": 0}
    with metadata_path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"filename", "partition", "signer"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"{metadata_path} must contain filename,partition,signer columns"
            )
        for row in reader:
            metadata[row["filename"].replace("\\", "/")] = row
            partition = row["partition"].strip().lower()
            if partition in official_counts:
                official_counts[partition] += 1

    items: list[dict[str, object]] = []
    stats = {
        "rows": 0, "missing_npz": 0, "unsupported_text": 0,
        "ctc_too_short": 0, "missing_metadata": 0,
        "official_train": official_counts["train"],
        "official_dev": official_counts["dev"],
        "official_test": official_counts["test"],
    }
    with index_path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"clip_id", "source", "text"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"{index_path} must contain clip_id,source,text columns")
        for row in reader:
            stats["rows"] += 1
            source = row["source"].strip().replace("\\", "/")
            meta = metadata.get(source)
            if meta is None:
                stats["missing_metadata"] += 1
                continue
            partition = meta["partition"].strip().lower()
            if partition not in {"train", "dev", "test"}:
                continue
            npz_path = index_path.parent / f"{int(row['clip_id']):05d}.npz"
            if not npz_path.is_file():
                stats["missing_npz"] += 1
                continue
            transcript = row["text"].strip().upper()
            try:
                target = encode(transcript)
            except ValueError:
                stats["unsupported_text"] += 1
                continue
            item = load_dynamic_clip(npz_path)
            if not ctc_fits(target, len(item["features"])):
                stats["ctc_too_short"] += 1
                continue
            item["transcription"] = transcript
            item["source"] = source
            item["signer"] = meta["signer"].strip()
            item["partition"] = partition
            items.append(item)
    return items, stats


def load_dynamic_test(test_dir: Path) -> tuple[list[dict[str, object]], dict[str, int]]:
    """Load only annotated local NPZ clips for the held-out test set."""
    items: list[dict[str, object]] = []
    stats = {"npz": 0, "unannotated": 0, "ctc_too_short": 0}
    for path in sorted(test_dir.glob("*.npz")):
        stats["npz"] += 1
        item = load_dynamic_clip(path)
        transcript = item["transcription"]
        if transcript is None:
            stats["unannotated"] += 1
            continue
        if not ctc_fits(encode(str(transcript)), len(item["features"])):
            stats["ctc_too_short"] += 1
            continue
        items.append(item)
    return items, stats


def chicago_partitions(
    items: list[dict[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """Use the dataset's published signer-disjoint train/dev/test assignments."""
    partitions = {
        name: [item for item in items if item.get("partition") == name]
        for name in ("train", "dev", "test")
    }
    missing = [name for name, clips in partitions.items() if not clips]
    if missing:
        raise ValueError(
            "No usable Chicago clips in official partition(s): " + ", ".join(missing)
        )
    return partitions["train"], partitions["dev"], partitions["test"]


def check_models(in_dim: int = 100, device: torch.device | None = None) -> None:
    """Run planned output-shape and causal-prefix checks."""
    device = device or torch.device("cpu")
    x = torch.randn(2, 100, in_dim, device=device)
    changed = x.clone()
    changed[:, 50:] = torch.randn_like(changed[:, 50:])
    for name, model in (
        ("gru", GRUBaseline(in_dim=in_dim, dropout=0.0)),
        ("conformer", FingerspellingModel(in_dim=in_dim, dropout=0.0)),
    ):
        model = model.to(device).eval()
        with torch.no_grad():
            original_logits = model(x)
            changed_logits = model(changed)
        if original_logits.shape != (2, 100, NUM_CLASSES):
            raise AssertionError(f"{name} produced shape {tuple(original_logits.shape)}")
        if not torch.allclose(
            original_logits[:, :50], changed_logits[:, :50], atol=1e-5, rtol=1e-5
        ):
            raise AssertionError(f"{name} failed the causal-prefix check")
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        print(
            f"{name}: output={tuple(original_logits.shape)}, "
            f"params={parameter_count:,}, causal=ok"
        )


def _evaluate_items(
    model: nn.Module,
    items: list[dict[str, object]],
    mean: np.ndarray,
    std: np.ndarray,
    batch_size: int,
    device: torch.device,
    label: str,
) -> None:
    if not items:
        print(f"{label}: no usable clips")
        return
    dataset = ClipDataset(items, mean, std)
    loader = DataLoader(
        dataset, batch_size=max(batch_size, 1), shuffle=False,
        collate_fn=collate_clips, num_workers=0,
    )
    cer, loss = evaluate(model, loader, device)
    print(f"{label}: clips={len(dataset)} loss={loss:.4f} CER={cer:.4f}")


def evaluate_checkpoint(
    checkpoint_path: Path,
    train_index: Path,
    metadata_csv: Path,
    challenge_dir: Path,
    batch_size: int,
    device_name: str | None,
    threads: int,
) -> None:
    """Evaluate on ChicagoFSWild's official test partition and optional local challenge clips."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    if threads > 0:
        torch.set_num_threads(threads)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_config = dict(checkpoint["config"])
    model_config.setdefault(
        "num_classes", int(checkpoint["model"]["ctc_head.weight"].shape[0])
    )
    model = MODEL_TYPES[checkpoint["model_name"]](**model_config).to(device)
    model.load_state_dict(checkpoint["model"])
    items, _stats = load_indexed_chicago(train_index, metadata_csv)
    _train_items, _dev_items, chicago_test_items = chicago_partitions(items)
    _evaluate_items(
        model, chicago_test_items, checkpoint["mean"], checkpoint["std"],
        batch_size, device, "ChicagoFSWild official test",
    )
    challenge_items, challenge_stats = load_dynamic_test(challenge_dir)
    print(
        f"recorded challenge clips: npz={challenge_stats['npz']} "
        f"unannotated={challenge_stats['unannotated']} "
        f"ctc_too_short={challenge_stats['ctc_too_short']}"
    )
    _evaluate_items(
        model, challenge_items, checkpoint["mean"], checkpoint["std"],
        batch_size, device, "recorded challenge",
    )


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    chicago_items, chicago_stats = load_indexed_chicago(
        args.train_index, args.metadata_csv
    )
    if not chicago_items:
        raise RuntimeError(f"No usable Chicago clips in {args.train_index}")
    train_items, dev_items, chicago_test_items = chicago_partitions(chicago_items)
    challenge_items, challenge_stats = load_dynamic_test(args.challenge_dir)

    if args.overfit_20:
        selected = random.Random(args.seed).sample(train_items, min(20, len(train_items)))
        train_items = selected
        dev_items = selected

    mean, std = compute_feature_stats(train_items)
    train_ds = ClipDataset(
        train_items, mean, std,
        augment=args.augment and not args.overfit_20,
        missing_frame_probability=args.missing_frame_probability,
        max_missing_frames=args.max_missing_frames,
        time_stretch_probability=args.time_stretch_probability,
        time_stretch_min=args.time_stretch_min,
        time_stretch_max=args.time_stretch_max,
        landmark_noise_std=args.landmark_noise_std,
    )
    dev_ds = ClipDataset(dev_items, mean, std)
    chicago_test_ds = ClipDataset(chicago_test_items, mean, std)
    challenge_ds = ClipDataset(challenge_items, mean, std) if challenge_items else None
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=not args.overfit_20,
        collate_fn=collate_clips, num_workers=0,
    )
    dev_loader = DataLoader(
        dev_ds, batch_size=max(args.batch_size, 16), shuffle=False,
        collate_fn=collate_clips, num_workers=0,
    )
    chicago_test_loader = DataLoader(
        chicago_test_ds, batch_size=max(args.batch_size, 16), shuffle=False,
        collate_fn=collate_clips, num_workers=0,
    )
    challenge_loader = (
        DataLoader(
            challenge_ds, batch_size=max(args.batch_size, 16), shuffle=False,
            collate_fn=collate_clips, num_workers=0,
        )
        if challenge_ds is not None else None
    )

    dropout = 0.0 if args.overfit_20 else args.dropout
    config: dict[str, Any] = {
        "in_dim": int(mean.shape[0] + 1),
        "dropout": dropout,
        "num_classes": NUM_CLASSES,
    }
    if args.model == "conformer":
        config.update(
            width=args.width,
            blocks=args.blocks,
            heads=args.heads,
            kernel=args.kernel,
            window=args.window,
            ff_multiplier=args.ff_multiplier,
        )
    else:
        config.update(hidden=args.hidden, layers=args.layers)
    model = MODEL_TYPES[args.model](**config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    total_steps = max(1, args.epochs * len(train_loader))
    warmup_steps = min(
        max(1, args.warmup_epochs * len(train_loader)), max(1, total_steps - 1)
    )

    def lr_factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    start_epoch = 0
    best_cer = float("inf")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_cer = float(checkpoint.get("best_cer", float("inf")))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    criterion = nn.CTCLoss(blank=BLANK, zero_infinity=True)
    print(
        f"Chicago rows={chicago_stats['rows']} usable={len(chicago_items)} "
        f"unsupported={chicago_stats['unsupported_text']} "
        f"short={chicago_stats['ctc_too_short']} missing_npz={chicago_stats['missing_npz']} "
        f"missing_metadata={chicago_stats['missing_metadata']} "
        f"official_counts=train:{chicago_stats['official_train']},"
        f"dev:{chicago_stats['official_dev']},test:{chicago_stats['official_test']}"
    )
    print(
        f"Chicago official split usable: train={len(train_ds)} "
        f"({len({str(item['signer']) for item in train_items})} signers), "
        f"dev={len(dev_ds)} ({len({str(item['signer']) for item in dev_items})} signers), "
        f"test={len(chicago_test_ds)} "
        f"({len({str(item['signer']) for item in chicago_test_items})} signers); "
        f"recorded challenge={len(challenge_items)} "
        f"(unannotated={challenge_stats['unannotated']}, "
        f"ctc_short={challenge_stats['ctc_too_short']}) device={device}"
    )

    for epoch in range(start_epoch, args.epochs):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            x = batch["x"].to(device)
            logits = model(x)
            log_probs = logits.log_softmax(-1).transpose(0, 1).contiguous()
            loss = criterion(
                log_probs,
                batch["targets"].to(device),
                batch["input_lengths"],
                batch["target_lengths"],
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())

        dev_cer, dev_loss = evaluate(model, dev_loader, device)
        train_loss = running_loss / max(1, len(train_loader))
        print(
            f"epoch={epoch + 1}/{args.epochs} train_loss={train_loss:.4f} "
            f"dev_loss={dev_loss:.4f} dev_CER={dev_cer:.4f}"
        )
        state = {
            "model": model.state_dict(),
            "model_name": args.model,
            "config": config,
            "mean": mean,
            "std": std,
            "chars": CHARS,
            "epoch": epoch,
            "best_cer": min(best_cer, dev_cer),
            "dev_cer": dev_cer,
            "train_source": str(args.train_index),
            "partition_source": str(args.metadata_csv),
            "challenge_source": str(args.challenge_dir),
        }
        if dev_cer < best_cer:
            best_cer = dev_cer
            state["best_cer"] = best_cer
            torch.save(state, args.output)
        last = dict(state)
        last.update(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict())
        torch.save(
            last,
            args.output.with_name(args.output.stem + "_last" + args.output.suffix),
        )

    if not args.output.is_file():
        raise RuntimeError(f"No best checkpoint was saved to {args.output}")
    best = torch.load(args.output, map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    chicago_test_cer, chicago_test_loss = evaluate(model, chicago_test_loader, device)
    print(
        f"ChicagoFSWild official test: clips={len(chicago_test_ds)} "
        f"loss={chicago_test_loss:.4f} CER={chicago_test_cer:.4f}"
    )
    if challenge_loader is not None:
        challenge_cer, challenge_loss = evaluate(model, challenge_loader, device)
        print(
            f"recorded challenge: clips={len(challenge_ds)} "
            f"loss={challenge_loss:.4f} CER={challenge_cer:.4f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a causal ASL fingerspelling CTC model"
    )
    parser.add_argument(
        "--train-index",
        type=Path,
        default=PROJECT_ROOT / "chicagofswild" / "results" / "index.csv",
    )
    parser.add_argument(
        "--metadata-csv", type=Path,
        default=PROJECT_ROOT / "chicagofswild" / "ChicagoFSWild" / "ChicagoFSWild.csv",
        help="ChicagoFSWild metadata containing official partition and signer columns",
    )
    parser.add_argument(
        "--challenge-dir", "--test-dir", dest="challenge_dir", type=Path,
        default=PROJECT_ROOT / "dataset_dynamic",
        help="Optional locally recorded clips, reported separately from official test",
    )
    parser.add_argument(
        "--model", choices=sorted(MODEL_TYPES), default="gru"
    )
    parser.add_argument(
        "--output", type=Path,
        default=PROJECT_ROOT / "results" / "seq_model_best.pt",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--ff-multiplier", type=int, default=2)
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--missing-frame-probability", type=float, default=0.35)
    parser.add_argument("--max-missing-frames", type=int, default=3)
    parser.add_argument("--time-stretch-probability", type=float, default=0.2)
    parser.add_argument("--time-stretch-min", type=float, default=0.9)
    parser.add_argument("--time-stretch-max", type=float, default=1.1)
    parser.add_argument("--landmark-noise-std", type=float, default=0.0015)
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--kernel", type=int, default=7)
    parser.add_argument("--window", type=int, default=60)
    parser.add_argument("--hidden", type=int, default=192)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--overfit-20", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--check-model", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.check_model:
        check_models()
    elif arguments.eval_only:
        if arguments.checkpoint is None:
            raise SystemExit("--eval-only requires --checkpoint PATH")
        evaluate_checkpoint(
            arguments.checkpoint,
            arguments.train_index,
            arguments.metadata_csv,
            arguments.challenge_dir,
            arguments.batch_size,
            arguments.device,
            arguments.threads,
        )
    else:
        train(arguments)





