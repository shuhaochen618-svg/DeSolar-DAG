"""Export seed-averaged MAE at each forecast origin for the complete benchmark."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def export(ckpt: Path, dest: Path) -> None:
    files = sorted(ckpt.glob("*.json"))
    if len(files) != 945:
        raise ValueError(f"Expected 945 runs in {ckpt}, found {len(files)}")
    banks = defaultdict(dict)
    strides = {}
    for path in files:
        run = json.loads(path.read_text(encoding="utf-8"))
        dataset, h = run["dataset"], int(run["pred_len"])
        stride, seed = int(run["eval_stride"]), int(run["seed"])
        if stride != strides.setdefault((dataset, h), stride) or stride <= 0:
            raise ValueError(f"Inconsistent evaluation stride in {path}")
        splits = ("seen", "unseen") if dataset.startswith("feederbw_") else ("seen",)
        for split in splits:
            key = (dataset, run["protocol"], h, split, run["model"])
            loss = np.load(path.with_name(f"{path.stem}_err_{split}.npy"), allow_pickle=False)
            if loss.ndim != 1 or len(loss) == 0 or not np.isfinite(loss).all() or (loss < 0).any():
                raise ValueError(f"Invalid errors for {key} at seed {seed}")
            if seed in banks[key]:
                raise ValueError(f"Duplicate run for {key} at seed {seed}")
            banks[key][seed] = loss

    rows, arrays = [], {}
    for i, (key, by_seed) in enumerate(sorted(banks.items())):
        if set(by_seed) != {42, 2024, 2025}:
            raise ValueError(f"Missing or unexpected seeds for {key}")
        # Preserve the checkpoint scan order and precision of the benchmark.
        losses = np.mean(np.stack(list(by_seed.values()), axis=0), axis=0)
        name = f"loss{i:04d}"
        arrays[name] = losses
        rows.append((name, *key, strides[(key[0], key[2])], len(by_seed), len(losses)))
    if len(rows) != 441:
        raise ValueError(f"Expected 441 loss series, found {len(rows)}")
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "index.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("array", "dataset", "protocol", "pred_len", "split", "model",
                         "eval_stride", "n_seeds", "n_origins"))
        writer.writerows(rows)
    np.savez_compressed(dest / "origin_mae.npz", **arrays)
    print(f"Exported {len(arrays)} loss series from {len(files)} runs to {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, default=Path("runs/full/ckpt"))
    parser.add_argument("--dest", type=Path, default=Path("runs/metrics"))
    args = parser.parse_args()
    export(args.ckpt, args.dest)
