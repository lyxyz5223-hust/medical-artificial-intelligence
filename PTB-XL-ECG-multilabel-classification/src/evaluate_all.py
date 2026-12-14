"""Evaluate every trained checkpoint on the frozen test split.

Runs ``evaluate_checkpoint`` over each checkpoint in ``outputs/checkpoints`` and
merges the per-model summaries into one table for the report.

Usage
-----
    python -m src.evaluate_all --data-root data/ptb_xl_1.0.3 --outputs outputs
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .evaluate import evaluate_checkpoint
from .utils import save_json


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default="data/ptb_xl_1.0.3")
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--num-workers", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.outputs)
    ckpts = sorted((out / "checkpoints").glob("*_best.pt"))
    if not ckpts:
        raise SystemExit(f"no checkpoints found under {out / 'checkpoints'}")

    summaries = []
    for ckpt in ckpts:
        print("=" * 78)
        print(f"EVAL {ckpt.name}")
        s = evaluate_checkpoint(
            str(ckpt), args.data_root, args.outputs,
            num_workers=args.num_workers, make_figures=True,
        )
        summaries.append(s)

    save_json({"models": summaries}, out / "tables" / "all_eval_results.json")

    print("=" * 78)
    header = f"{'model':20s} {'mAUC':>7s} {'mAP':>7s} {'mF1':>7s} {'microF1':>8s}"
    print(header)
    print("-" * len(header))
    for s in summaries:
        t = s["test"]["per_label"]
        print(
            f"{s['name']:20s} {t['macro_auroc']:7.4f} {t['macro_auprc']:7.4f} "
            f"{t['macro_f1']:7.4f} {t['micro_f1']:8.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
