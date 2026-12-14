"""Exploratory data analysis for PTB-XL.

Fulfils task-book 任务 1: record count, patient count, per-label positive counts
and rates, label co-occurrence, and how many ECGs carry more than one label.
Also profiles the quality/noise flags so the report can argue about data quality
and label noise.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data import (
    LEAD_NAMES,
    SAMPLING_RATE,
    SIGNAL_LENGTH,
    load_metadata,
    read_record,
)
from .labels import LABEL_COLORS, LABEL_DESCRIPTIONS, LABEL_ORDER, summarise_label_stats
from .metrics import label_cooccurrence
from .utils import save_json


def style():
    """Shared matplotlib styling."""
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


def dataset_summary(frame: pd.DataFrame, Y: np.ndarray) -> dict:
    """Headline counts that the report and PPT both quote."""
    stats = summarise_label_stats(Y)
    n = len(frame)
    card = Y.sum(axis=1)
    return {
        "n_records": int(n),
        "n_patients": int(frame["patient_id"].nunique()),
        "n_labels_total": int(Y.sum()),
        "mean_labels_per_record": float(card.mean()),
        "n_multi_label": int((card >= 2).sum()),
        "multi_label_rate": float((card >= 2).mean()),
        "n_single_label": int((card == 1).sum()),
        "n_zero_label": int((card == 0).sum()),
        "label_stats": stats.to_dict(orient="records"),
        "cardinality_hist": {int(k): int((card == k).sum()) for k in range(6)},
        "signal_shape": [12, SIGNAL_LENGTH],
        "sampling_rate_hz": SAMPLING_RATE,
        "duration_s": SIGNAL_LENGTH / SAMPLING_RATE,
        "leads": list(LEAD_NAMES),
        "n_folds": int(frame["strat_fold"].nunique()),
        "patients_crossing_folds": int(
            (frame.groupby("patient_id")["strat_fold"].nunique() > 1).sum()
        ),
        "age_mean": float(frame["age"].mean()) if "age" in frame else None,
        "male_rate": float((frame["sex"] == 1).mean()) if "sex" in frame else None,
    }


def plot_label_counts(stats: pd.DataFrame, out: Path) -> None:
    plt = style()
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    colors = [LABEL_COLORS[n] for n in stats["label"]]
    bars = ax.bar(stats["label"], stats["positives"], color=colors, width=0.62)
    ax.set_ylabel("positive records")
    ax.set_title(f"Label distribution (N = {int(stats['positives'].sum())} positives)")
    ax.grid(axis="x", visible=False)
    for bar, (_, row) in zip(bars, stats.iterrows()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 120,
                f"{int(row['positives'])}\n{row['positive_rate']*100:.1f}%",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, stats["positives"].max() * 1.22)
    ax.set_xlabel("diagnostic superclass")
    fig.tight_layout()
    fig.savefig(out / "label_distribution.png", bbox_inches="tight")
    plt.close(fig)


def plot_cooccurrence(Y: np.ndarray, out: Path) -> pd.DataFrame:
    """Raw co-occurrence counts plus row-normalised conditional probability."""
    plt = style()
    co = label_cooccurrence(Y)
    row_norm = co / np.maximum(co.diagonal()[:, None], 1)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    for ax, mat, title, is_int in [
        (axes[0], co, "Co-occurrence counts", True),
        (axes[1], row_norm, "P(column | row)", False),
    ]:
        im = ax.imshow(mat, cmap="YlGnBu")
        ax.set_xticks(range(5), LABEL_ORDER, rotation=30)
        ax.set_yticks(range(5), LABEL_ORDER)
        ax.set_title(title, fontsize=10)
        for (r, c), v in np.ndenumerate(mat):
            txt = f"{int(v)}" if is_int else f"{v:.2f}"
            ax.text(c, r, txt, ha="center", va="center", fontsize=8,
                    color="white" if v > mat.max() * 0.6 else "black")
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Label co-occurrence (diagonal = positives)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "label_cooccurrence.png", bbox_inches="tight")
    plt.close(fig)
    return pd.DataFrame(co, index=LABEL_ORDER, columns=LABEL_ORDER)


def plot_cardinality(Y: np.ndarray, out: Path) -> None:
    plt = style()
    counts = [int((Y.sum(axis=1) == k).sum()) for k in range(6)]
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    bars = ax.bar(range(6), counts, color="#00798C", width=0.6)
    ax.set_xticks(range(6))
    ax.set_xlabel("number of positive labels per record")
    ax.set_ylabel("records")
    ax.set_title("Label cardinality - direct evidence for multi-label modelling")
    ax.grid(axis="x", visible=False)
    peak = max(counts)
    for bar, c in zip(bars, counts):
        if c:
            ax.text(bar.get_x() + bar.get_width() / 2, c + peak * 0.02,
                    f"{c}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "label_cardinality.png", bbox_inches="tight")
    plt.close(fig)


def plot_class_examples(frame: pd.DataFrame, Y: np.ndarray, paths: dict, out: Path) -> None:
    """One representative 12-lead strip per superclass."""
    plt = style()
    fig, axes = plt.subplots(5, 1, figsize=(9.2, 10.4), sharex=True)

    for r, name in enumerate(LABEL_ORDER):
        col = LABEL_ORDER.index(name)
        cand = np.flatnonzero((Y[:, col] == 1) & (Y.sum(axis=1) == 1))
        if cand.size == 0:
            cand = np.flatnonzero(Y[:, col] == 1)
        idx = int(cand[0])
        ecg_id = int(frame.index[idx])
        sig = read_record(paths[ecg_id])

        ax = axes[r]
        # Fixed row pitch from the largest excursion across all 12 leads.
        # A per-lead pitch (np.ptp of that lead alone) made low-amplitude leads
        # such as III/aVF collapse onto their neighbours, so the 12 traces
        # visually overlapped instead of forming readable stacked strips.
        step = float(np.max(np.ptp(sig, axis=1))) * 1.05 + 0.2
        offset = 0.0
        for lead in range(12):
            trace = sig[lead]
            ax.plot(np.arange(SIGNAL_LENGTH) / SAMPLING_RATE, trace + offset,
                    lw=0.7, color="#1f2d3d")
            ax.text(-0.18, offset, LEAD_NAMES[lead], ha="right", va="center",
                    fontsize=7, color="#57606a")
            offset -= step
        ax.set_yticks([])
        ax.set_xlim(-0.45, SIGNAL_LENGTH / SAMPLING_RATE)
        ax.set_title(f"{name} - ecg_id {ecg_id} ({LABEL_DESCRIPTIONS[name]})",
                     fontsize=9, loc="left")
        ax.grid(False)

    axes[-1].set_xlabel("time (s)")
    fig.suptitle("Representative 12-lead ECG per superclass (100 Hz, 10 s)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "class_examples.png", bbox_inches="tight")
    plt.close(fig)


def plot_signal_statistics(frame: pd.DataFrame, paths: dict, out: Path,
                           n_sample: int = 600, seed: int = 42) -> dict:
    """Per-lead amplitude distribution and per-record sampling sanity."""
    plt = style()
    rng = np.random.default_rng(seed)
    ids = rng.choice(np.asarray(frame.index), size=min(n_sample, len(frame)), replace=False)

    per_lead_std = np.zeros((len(ids), 12), dtype=np.float32)
    amp_max = np.zeros((len(ids), 12), dtype=np.float32)
    for k, ecg_id in enumerate(ids):
        sig = read_record(paths[int(ecg_id)])
        per_lead_std[k] = sig.std(axis=1)
        amp_max[k] = np.abs(sig).max(axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    axes[0].boxplot([per_lead_std[:, i] for i in range(12)], tick_labels=LEAD_NAMES,
                    showfliers=False)
    axes[0].set_title("Per-lead std of signal (mV)", fontsize=10)
    axes[0].set_ylabel("std (mV)")
    plt.setp(axes[0].get_xticklabels(), rotation=45, ha="right")

    nan_count = int(np.isnan(per_lead_std).sum())
    axes[1].hist(amp_max.ravel(), bins=60, color="#00798C", alpha=0.85)
    axes[1].set_yscale("log")
    axes[1].set_title(f"Per-lead max |amplitude| (n={len(ids)} records)", fontsize=10)
    axes[1].set_xlabel("max |mV|")
    axes[1].set_ylabel("lead-records (log)")
    axes[1].axvline(10.0, color="#D1495B", ls="--", lw=1.2, label="clip at 10 mV")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out / "signal_statistics.png", bbox_inches="tight")
    plt.close(fig)

    return {
        "per_lead_std_mean": per_lead_std.mean(axis=0).tolist(),
        "per_lead_std_median": np.median(per_lead_std, axis=0).tolist(),
        "amp_max_p99": float(np.percentile(amp_max, 99)),
        "frac_beyond_10mv": float((amp_max > 10.0).mean()),
        "n_nan_leads": nan_count,
        "n_sampled": int(len(ids)),
    }


def noise_profile(frame: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Share of records carrying each quality/physiology flag."""
    fields = ["baseline_drift", "static_noise", "burst_noise",
              "electrodes_problems", "extra_beats", "pacemaker"]
    rows = []
    for f in fields:
        if f not in frame.columns:
            continue
        s = frame[f]
        flagged = s.notna() & (s.astype(str).str.strip() != "")
        rows.append({"field": f, "flagged": int(flagged.sum()), "rate": float(flagged.mean())})
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    plt = style()
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    bars = ax.bar(df["field"], df["rate"] * 100, color="#EDAE49", width=0.6)
    ax.set_ylabel("% of records")
    ax.set_title("Signal-quality and physiology flags in ptbxl_database.csv")
    ax.grid(axis="x", visible=False)
    plt.setp(ax.get_xticklabels(), rotation=18, ha="right")
    for bar, v in zip(bars, df["rate"] * 100):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15,
                f"{v:.1f}%", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "noise_profile.png", bbox_inches="tight")
    plt.close(fig)
    return df


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/ptb_xl_1.0.3")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--keep-unlabelled", action="store_true",
                    help="keep the 411 records without a diagnostic statement")
    args = ap.parse_args()

    out = Path(args.out)
    fig_dir, table_dir = out / "figures", out / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_metadata(args.data, drop_unlabelled=not args.keep_unlabelled,
                           cache_csv=out / "cache" / "metadata.csv")
    frame, Y, paths = bundle.frame, bundle.labels, bundle.paths
    print(f"[eda] {len(frame)} records, {frame['patient_id'].nunique()} patients")

    summary = dataset_summary(frame, Y)
    save_json(summary, table_dir / "eda_summary.json")

    stats = summarise_label_stats(Y)
    stats.to_csv(table_dir / "label_stats.csv", index=False)

    co = plot_cooccurrence(Y, fig_dir)
    co.to_csv(table_dir / "label_cooccurrence.csv")

    rows = []
    for i, a in enumerate(LABEL_ORDER):
        for j, b in enumerate(LABEL_ORDER):
            if i == j:
                continue
            denom = max(int(Y[:, i].sum()), 1)
            rows.append({"if_label": a, "then_label": b,
                         "count": int(co.iloc[i, j]),
                         "probability": float(co.iloc[i, j] / denom)})
    pd.DataFrame(rows).to_csv(table_dir / "label_conditional.csv", index=False)

    plot_label_counts(stats, fig_dir)
    plot_cardinality(Y, fig_dir)
    plot_class_examples(frame, Y, paths, fig_dir)
    sig_stats = plot_signal_statistics(frame, paths, fig_dir)
    save_json(sig_stats, table_dir / "signal_statistics.json")

    noise = noise_profile(frame, fig_dir)
    if not noise.empty:
        noise.to_csv(table_dir / "noise_profile.csv", index=False)

    fold_rows = []
    for fold in sorted(frame["strat_fold"].unique()):
        mask = (frame["strat_fold"] == fold).to_numpy()
        sub = frame[mask]
        row = {"fold": int(fold), "n_records": int(len(sub)),
               "n_patients": int(sub["patient_id"].nunique())}
        for i, name in enumerate(LABEL_ORDER):
            row[f"n_{name}"] = int(Y[mask, i].sum())
        fold_rows.append(row)
    pd.DataFrame(fold_rows).to_csv(table_dir / "fold_composition.csv", index=False)

    print(f"[eda] figures -> {fig_dir}")
    for name in LABEL_ORDER:
        row = stats[stats["label"] == name].iloc[0]
        print(f"      {name:5s} {int(row['positives']):5d} "
              f"({row['positive_rate']*100:5.1f}%)")
    print(f"      multi-label (>=2): {summary['n_multi_label']} "
          f"({summary['multi_label_rate']*100:.1f}%)")
    print(f"      cross-fold patients: {summary['patients_crossing_folds']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
