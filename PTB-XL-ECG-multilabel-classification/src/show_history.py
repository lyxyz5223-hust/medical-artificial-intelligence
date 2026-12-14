"""Print a training history summary from a config's log JSON.

Usage
-----
    python -m src.show_history outputs/logs/resnet1d_history.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", nargs="+", help="history JSON file(s)")
    args = ap.parse_args()

    for p in args.path:
        data = json.loads(Path(p).read_text(encoding="utf-8"))
        hist = data.get("history", [])
        print(f"== {Path(p).stem}  best_epoch={data.get('best_epoch')}  "
              f"epochs={len(hist)}")
        for r in hist:
            print(
                f"   ep{r['epoch']:02d} loss={r['train_loss']:.4f} "
                f"mAUC={r['val_macro_auroc']:.4f} mAP={r['val_macro_auprc']:.4f} "
                f"mF1={r['val_macro_f1_at_0.5']:.4f} ({r['seconds']}s)"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
