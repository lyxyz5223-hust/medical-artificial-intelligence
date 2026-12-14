"""Run the whole experiment matrix sequentially and collect results.

Usage
-----
    python -m src.run_all --data-root data/ptb_xl_1.0.3 --outputs outputs

Each experiment writes its own checkpoint, history log and result JSON, so a
failure in one run does not invalidate the others; the loop records failures and
carries on.
"""

from __future__ import annotations

import argparse
import time
import traceback
from pathlib import Path

from .train import run_training
from .utils import TrainConfig, save_json

# (config file, epochs override or None, note)
EXPERIMENTS: list[tuple[str, int | None, str]] = [
    ("configs/e1_resnet1d.yaml", 30, "主模型：ResNet1D + BCE，无增强无加权"),
    ("configs/e2_resnet1d_aug.yaml", 30, "消融：+ 数据增强"),
    ("configs/e3_resnet1d_posw.yaml", 30, "消融：+ 类别权重"),
    ("configs/e4_cnn_lstm.yaml", 30, "结构对比：CNN + BiLSTM + 注意力池化"),
    ("configs/e5_mlp_flat.yaml", 25, "结构对比：展平 MLP（不含卷积）"),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--outputs", default=None)
    ap.add_argument("--only", nargs="*", default=None,
                    help="run only these config files (substring match)")
    ap.add_argument("--epochs-scale", type=float, default=1.0,
                    help="scale all epoch counts (use 0.2 for a quick pass)")
    args = ap.parse_args()

    results = []
    failures = []
    t_all = time.time()

    for cfg_path, epochs, note in EXPERIMENTS:
        if args.only and not any(k in cfg_path for k in args.only):
            continue

        cfg = TrainConfig.from_yaml(cfg_path)
        if args.data_root:
            cfg.data_root = args.data_root
        if args.outputs:
            cfg.output_dir = args.outputs
        if epochs is not None:
            cfg.epochs = max(1, int(round(epochs * args.epochs_scale)))

        print("=" * 78)
        print(f"RUN {cfg.experiment_id} {note}")
        print(f"    config={cfg_path} epochs={cfg.epochs}")
        t0 = time.time()
        try:
            res = run_training(cfg)
            res["note"] = note
            res["config_file"] = cfg_path
            results.append(res)
        except Exception as exc:  # noqa: BLE001 - keep the sweep going
            print(f"    FAILED: {exc}")
            traceback.print_exc()
            failures.append({"config": cfg_path, "error": str(exc)})
        print(f"    wall time {time.time()-t0:.0f}s")

    out = Path(args.outputs or "outputs")
    save_json(
        {
            "results": results,
            "failures": failures,
            "total_seconds": round(time.time() - t_all, 1),
        },
        out / "tables" / "all_training_results.json",
    )

    print("=" * 78)
    print(f"{len(results)} succeeded, {len(failures)} failed, "
          f"{time.time()-t_all:.0f}s total")
    for r in results:
        print(f"  {r['name']:18s} val mAUC {r['val_macro_auroc']:.4f} "
              f"val mAP {r['val_macro_auprc']:.4f}  best ep {r['best_epoch']}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
