"""Print the full benchmark plan, or execute it with --run."""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("feederbw_1h", "feederbw_15m", "ausgrid_vf_1h",
            "ptprosumer_1h", "ptprosumer_15m")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Start fitting models")
    parser.add_argument("--resume", action="store_true", help="Continue an identical interrupted run")
    parser.add_argument("--name", default="full", help="Output folder name under runs/")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not args.name or args.name in (".", "..") or any(c in args.name for c in "/\\:"):
        parser.error("Use a single folder name for --name")
    out = Path("runs") / args.name
    if (ROOT / out).resolve().parent != (ROOT / "runs").resolve():
        parser.error("The output directory must be inside runs/")
    bundles = [Path("data/processed") / f"{ds}.npz" for ds in DATASETS]
    if args.run:
        missing = [str(p) for p in bundles if not (ROOT / p).is_file()]
        if missing:
            parser.error("Prepare missing inputs first: " + ", ".join(missing))
        if (ROOT / out).exists() and not args.resume:
            parser.error("Choose a new --name or use --resume for an identical run")
        import lightgbm  # noqa: F401
        import torch
        print("PyTorch", torch.__version__, "CUDA available", torch.cuda.is_available())

    commands = [["src/run_experiments.py", "--mode", "full", "--npz", str(p),
                 "--batch_size", "512", "--workers", str(args.workers),
                 "--out_dir", str(out)] for p in bundles]
    commands.append(["src/run_experiments.py", "--aggregate_only", "--out_dir", str(out)])
    commands.append(["scripts/export_errors.py", "--ckpt", str(out / "ckpt"),
                     "--dest", str(out / "statistics")])
    for command in commands:
        print("python", subprocess.list2cmdline(command), flush=True)
        if args.run:
            subprocess.run([sys.executable, *command], cwd=ROOT, check=True)
    if not args.run:
        print("Plan only. Pass --run to execute all 945 fits.")


if __name__ == "__main__":
    main()
