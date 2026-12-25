from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from dataset import load_dynamic_clip
from model import FingerspellingModel, GRUBaseline
from train import greedy_decode

MODEL_TYPES = {"conformer": FingerspellingModel, "gru": GRUBaseline}


def predict_clip(checkpoint_path: Path, clip_path: Path) -> str:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_name = checkpoint["model_name"]
    model_config = dict(checkpoint["config"])
    model_config.setdefault(
        "num_classes", int(checkpoint["model"]["ctc_head.weight"].shape[0])
    )
    model = MODEL_TYPES[model_name](**model_config)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    clip = load_dynamic_clip(clip_path)
    features = np.asarray(clip["features"], dtype=np.float32)
    present = np.asarray(clip["present"], dtype=np.bool_)
    mean = np.asarray(checkpoint["mean"], dtype=np.float32)
    std = np.asarray(checkpoint["std"], dtype=np.float32)
    if features.shape[1] != mean.shape[0] or std.shape != mean.shape:
        raise ValueError("Checkpoint normalization stats do not match the clip features")
    x = (features - mean) / std
    x[~present] = 0.0
    x = np.concatenate([x, present[:, None].astype(np.float32)], axis=1)

    with torch.no_grad():
        logits = model(torch.from_numpy(x[None].astype(np.float32)))
    return greedy_decode(logits[0], len(x))


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe one complete landmark NPZ clip")
    parser.add_argument("clip", type=Path, help="Path to a .npz dynamic clip")
    parser.add_argument(
        "--checkpoint", type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "seq_model_best.pt",
    )
    args = parser.parse_args()
    print(predict_clip(args.checkpoint, args.clip))


if __name__ == "__main__":
    main()
