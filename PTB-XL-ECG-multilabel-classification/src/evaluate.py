"""Evaluation, threshold selection and figure generation.

Threshold policy (task book: "若调阈值，只能使用验证集"):
    1. thresholds are chosen on the **validation** split by maximising per-label F1;
    2. a single global threshold maximising macro-F1 is reported as a comparison;
    3. both are frozen, then applied to the test split for the final numbers.

The test split is read here and nowhere else.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import (
    LEAD_NAMES,
    SAMPLING_RATE,
    SIGNAL_LENGTH,
    Normalizer,
    PTBXLDataset,
    SignalStore,
    build_signal_cache,
    build_splits,
    load_metadata,
    make_loader,
)
from .labels import LABEL_COLORS, LABEL_ORDER
from .metrics import (
    aggregate_metrics,
    per_label_confusion,
    tune_global_threshold,
    tune_thresholds_per_label,
)
from .models import build_model
from .utils import load_json, save_json, set_seed


def style():
    """Shared matplotlib styling for every figure in this project."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 160,
            "font.size": 10,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
        }
    )
    return plt


def load_checkpoint(ckpt_path: str, device: torch.device):
    """Rebuild a model from a checkpoint."""
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = state["config"]
    model = build_model(cfg["model"], **cfg.get("model_kwargs", {})).to(device)
    model.load_state_dict(state["model_state"])
    model.eval()
    return model, state


def predict_split(
    model,
    store: SignalStore,
    labels: np.ndarray,
    indices: np.ndarray,
    normalizer: Normalizer,
    *,
    batch_size: int = 256,
    num_workers: int = 0,
    device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(y_true, y_prob)`` for one split, in frame order."""
    device = device or torch.device("cpu")
    ds = PTBXLDataset(store, labels, indices, normalizer, augment_cfg=None)
    loader = make_loader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model.eval()
    probs, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device, non_blocking=True))
            probs.append(torch.sigmoid(logits).float().cpu().numpy())
            targets.append(y.numpy())
    return np.concatenate(targets), np.concatenate(probs)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_roc_pr(y_true: np.ndarray, y_prob: np.ndarray, fig_dir: Path,
                suffix: str = "") -> None:
    """Per-label ROC and PR curves side by side."""
    plt = style()
    from sklearn.metrics import auc, precision_recall_curve, roc_curve

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ax_roc, ax_pr = axes

    for i, name in enumerate(LABEL_ORDER):
        yt, yp = y_true[:, i], y_prob[:, i]
        fpr, tpr, _ = roc_curve(yt, yp)
        ax_roc.plot(fpr, tpr, color=LABEL_COLORS[name], lw=1.6,
                    label=f"{name} (AUC={auc(fpr, tpr):.3f})")
        prec, rec, _ = precision_recall_curve(yt, yp)
        ax_pr.plot(rec, prec, color=LABEL_COLORS[name], lw=1.6,
                   label=f"{name} (AP={auc(rec, prec):.3f})")

    ax_roc.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.6)
    ax_roc.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves")
    ax_pr.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curves")
    ax_roc.legend(fontsize=8, loc="lower right")
    ax_pr.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(fig_dir / f"roc_pr_curves{suffix}.png", bbox_inches="tight")
    plt.close(fig)


def plot_confusions(y_true: np.ndarray, y_prob: np.ndarray, thresholds,
                    fig_dir: Path, suffix: str = "") -> None:
    """A 2x2 confusion matrix per label, laid out 2x3."""
    plt = style()
    cms = per_label_confusion(y_true, y_prob, thresholds)
    thrs = np.asarray(thresholds, dtype=float).ravel()

    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.6))
    for ax, name in zip(axes.ravel(), LABEL_ORDER):
        cm = cms[name]
        ax.imshow(cm, cmap="Blues", vmin=0)
        t = thrs[LABEL_ORDER.index(name)] if thrs.size == 5 else thrs[0]
        ax.set_title(f"{name}  (t={t:.2f})", fontsize=9)
        ax.set_xticks([0, 1], ["pred 0", "pred 1"])
        ax.set_yticks([0, 1], ["true 0", "true 1"])
        for (r, c), v in np.ndenumerate(cm):
            ax.text(c, r, f"{v}", ha="center", va="center", fontsize=10,
                    color="white" if v > cm.max() * 0.6 else "black")
        ax.grid(False)
    axes.ravel()[-1].axis("off")
    fig.tight_layout()
    fig.savefig(fig_dir / f"confusion_matrices{suffix}.png", bbox_inches="tight")
    plt.close(fig)


def plot_cooccurrence(y_true: np.ndarray, y_prob: np.ndarray, thresholds,
                      fig_dir: Path, suffix: str = "") -> None:
    """Ground-truth vs predicted label co-occurrence heatmaps."""
    plt = style()
    thrs = np.asarray(thresholds, dtype=float).ravel()
    if thrs.size == 1:
        thrs = np.repeat(thrs, 5)
    yhat = (y_prob >= thrs[None, :]).astype(np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    for ax, (mat, title) in zip(
        axes,
        [(y_true.T @ y_true, "Ground-truth co-occurrence"),
         (yhat.T @ yhat, "Predicted co-occurrence")],
    ):
        im = ax.imshow(mat, cmap="YlOrRd")
        ax.set_xticks(range(5), LABEL_ORDER, rotation=30)
        ax.set_yticks(range(5), LABEL_ORDER)
        ax.set_title(title, fontsize=10)
        for (r, c), v in np.ndenumerate(mat):
            ax.text(c, r, f"{int(v)}", ha="center", va="center", fontsize=8,
                    color="white" if v > mat.max() * 0.6 else "black")
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(fig_dir / f"label_cooccurrence_pred{suffix}.png", bbox_inches="tight")
    plt.close(fig)


def plot_training_curve(history_path: Path, fig_dir: Path, name: str) -> None:
    """Training loss and validation macro-AUROC across epochs."""
    data = load_json(history_path)
    hist = data["history"]
    if not hist:
        return
    plt = style()
    epochs = [h["epoch"] for h in hist]

    fig, ax1 = plt.subplots(figsize=(6.6, 4.0))
    ax1.plot(epochs, [h["train_loss"] for h in hist], color="#2E86AB", lw=1.8)
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("train loss", color="#2E86AB")
    ax1.tick_params(axis="y", labelcolor="#2E86AB")

    ax2 = ax1.twinx()
    ax2.plot(epochs, [h["val_macro_auroc"] for h in hist], color="#D1495B", lw=1.8)
    ax2.set_ylabel("val macro AUROC", color="#D1495B")
    ax2.tick_params(axis="y", labelcolor="#D1495B")
    ax2.grid(False)
    best = data.get("best_epoch")
    if best:
        ax2.axvline(best, ls="--", lw=0.9, color="gray", alpha=0.7)
        ax2.annotate(f"best epoch {best}", xy=(best, min(h["val_macro_auroc"] for h in hist)),
                     xytext=(4, 8), textcoords="offset points", fontsize=8, color="gray")

    ax1.set_title(f"Training curve - {name}", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / f"training_curve_{name}.png", bbox_inches="tight")
    plt.close(fig)


def plot_threshold_sweep(y_true: np.ndarray, y_prob: np.ndarray, fig_dir: Path,
                         chosen: np.ndarray, suffix: str = "") -> None:
    """macro-F1 versus the global threshold on validation data."""
    plt = style()
    from sklearn.metrics import f1_score

    grid = np.arange(0.05, 0.96, 0.01)
    macro = [float(f1_score(y_true, (y_prob >= t).astype(int), average="macro",
                            zero_division=0)) for t in grid]

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(grid, macro, color="#00798C", lw=1.9)
    best_i = int(np.argmax(macro))
    ax.scatter([grid[best_i]], [macro[best_i]], color="#D1495B", zorder=5, s=28)
    ax.annotate(f"max macro-F1 {macro[best_i]:.3f}\nat t={grid[best_i]:.2f}",
                xy=(grid[best_i], macro[best_i]), xytext=(8, -18),
                textcoords="offset points", fontsize=8.5, color="#D1495B")
    for t in np.unique(np.round(chosen, 2)):
        ax.axvline(t, ls=":", lw=1.0, color="#9aa5b1")
    ax.set_xlabel("global threshold")
    ax.set_ylabel("macro F1 (validation)")
    ax.set_title("Threshold sweep - validation split only", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / f"threshold_sweep{suffix}.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main evaluation entry point
# ---------------------------------------------------------------------------


def evaluate_checkpoint(
    ckpt_path: str,
    data_root: str,
    output_dir: str = "outputs",
    *,
    device_spec: str = "auto",
    num_workers: int = 0,
    make_figures: bool = True,
) -> dict:
    """Tune thresholds on val, score test once, write tables and figures."""
    set_seed(42)
    if device_spec == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_spec)

    out = Path(output_dir)
    fig_dir = out / "figures"
    table_dir = out / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    model, state = load_checkpoint(ckpt_path, device)
    cfg = state["config"]
    name = cfg["name"]
    normalizer = Normalizer.from_dict(state["norm_stats"])

    bundle = load_metadata(data_root, drop_unlabelled=cfg.get("drop_unlabelled", True),
                           cache_csv=out / "cache" / "metadata.csv")
    splits = build_splits(bundle.frame)
    store = SignalStore(build_signal_cache(bundle, out / "cache"))

    # ---- validation: choose thresholds -----------------------------------
    y_val, p_val = predict_split(model, store, bundle.labels, splits["val"],
                                 normalizer, num_workers=num_workers, device=device)
    thr_per_label = tune_thresholds_per_label(y_val, p_val)
    thr_global = tune_global_threshold(y_val, p_val)
    print(f"[{name}] per-label thresholds: {[round(float(t), 2) for t in thr_per_label]}")
    print(f"[{name}] global threshold    : {thr_global:.2f}")

    val_metrics = aggregate_metrics(y_val, p_val, thr_per_label)
    pd.DataFrame([m.as_dict() for m in val_metrics.per_label]).to_csv(
        table_dir / f"metrics_val_{name}.csv", index=False
    )
    save_json(val_metrics.as_dict(), table_dir / f"metrics_val_summary_{name}.json")

    # ---- test: frozen thresholds, single use ------------------------------
    y_test, p_test = predict_split(model, store, bundle.labels, splits["test"],
                                   normalizer, num_workers=num_workers, device=device)

    schemes = {"per_label": thr_per_label, "global": float(thr_global), "fixed_0.5": 0.5}
    rows = []
    results = {}
    for scheme, thr in schemes.items():
        agg = aggregate_metrics(y_test, p_test, thr)
        results[scheme] = agg
        for m in agg.per_label:
            row = m.as_dict()
            row["scheme"] = scheme
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(table_dir / f"metrics_test_{name}.csv", index=False)

    summary = {
        "name": name,
        "checkpoint": str(ckpt_path),
        "best_epoch": state.get("epoch"),
        "thresholds": {"per_label": [float(t) for t in thr_per_label],
                       "global": float(thr_global)},
        "val": val_metrics.as_dict(),
        "test": {k: v.as_dict() for k, v in results.items()},
        "n_test": int(y_test.shape[0]),
        "n_val": int(y_val.shape[0]),
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
    }
    save_json(summary, table_dir / f"eval_{name}.json")

    # ---- figures ---------------------------------------------------------
    if make_figures:
        # Suffix with the model name: evaluate_all() loops over every checkpoint,
        # so unsuffixed files would be silently overwritten by the last model.
        plot_roc_pr(y_test, p_test, fig_dir, suffix=f"_{name}")
        plot_confusions(y_test, p_test, thr_per_label, fig_dir, suffix=f"_{name}")
        plot_cooccurrence(y_test, p_test, thr_per_label, fig_dir, suffix=f"_{name}")
        plot_threshold_sweep(y_val, p_val, fig_dir, thr_per_label, suffix=f"_{name}")
        hist = out / "logs" / f"{name}_history.json"
        if hist.exists():
            plot_training_curve(hist, fig_dir, name)

    np.savez(
        table_dir / f"preds_test_{name}.npz",
        y_true=y_test, y_prob=p_test,
        ecg_ids=bundle.frame.index[splits["test"]].to_numpy(),
        thresholds=thr_per_label,
    )

    main_ = results["per_label"]
    print(f"[{name}] test macro AUROC {main_.macro_auroc:.4f} | "
          f"macro AUPRC {main_.macro_auprc:.4f} | macro F1 {main_.macro_f1:.4f} | "
          f"micro F1 {main_.micro_f1:.4f}")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-root", default="data/ptb_xl_1.0.3")
    ap.add_argument("--output-dir", default="outputs")
    ap.add_argument("--split", default="test", choices=["test"], help="only test is scored")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    evaluate_checkpoint(
        args.ckpt, args.data_root, args.output_dir,
        device_spec=args.device, num_workers=args.num_workers,
        make_figures=not args.no_figures,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
