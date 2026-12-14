"""Error-case analysis for the test split.

The task book requires at least five analysed misclassifications covering the
interesting failure modes.  This module selects a deliberately varied panel
rather than only the worst cases, and renders each one with its 12-lead
waveform, the clinical report text and the predicted probabilities.

Selection strategies (up to 7 cases):
    1-2  confident false positives  (p >= 0.90, truth = 0)
    3-4  confident false negatives  (p <= 0.10, truth = 1)
    5    a HYP miss (weakest class by F1)
    6    a record flagged with signal-quality problems
    7    a multi-label record (>= 3 labels) with at least one error
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data import LEAD_NAMES, SAMPLING_RATE, SIGNAL_LENGTH, load_metadata, read_record
from .labels import LABEL_COLORS, LABEL_ORDER


def _style():
    """Reuse the project-wide matplotlib style (incl. CJK font fallback).

    Sharing one style function matters: annotations here are Chinese, and a
    local rcParams block without the CJK font list renders them as tofu boxes.
    """
    from .evaluate import style

    return style()


def build_error_table(
    frame: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray,
    ecg_ids: np.ndarray,
) -> pd.DataFrame:
    """One row per (record, label) with any error, sorted by severity."""
    thr = np.asarray(thresholds).ravel()
    yhat = (y_prob >= thr[None, :]).astype(int)

    rows = []
    for r in range(y_true.shape[0]):
        probs = y_prob[r]
        for c, name in enumerate(LABEL_ORDER):
            if yhat[r, c] == y_true[r, c]:
                continue
            err = "FP" if y_true[r, c] == 0 else "FN"
            rows.append({
                "ecg_id": int(ecg_ids[r]),
                "row": r,
                "label": name,
                "error": err,
                "prob": float(probs[c]),
                "threshold": float(thr[c]),
                "severity": float(abs(probs[c] - thr[c])),
                "n_true_labels": int(y_true[r].sum()),
                "true_labels": ",".join(n for n, v in zip(LABEL_ORDER, y_true[r]) if v),
            })

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(["severity", "n_true_labels"], ascending=[False, False])


def select_cases(
    errors: pd.DataFrame,
    frame: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ecg_ids: np.ndarray,
    per_label_f1: dict[str, float],
    max_cases: int = 7,
) -> list[dict]:
    """Pick a panel that covers the five interesting failure modes."""
    chosen: list[dict] = []
    used_rows: set[int] = set()

    def add(row: pd.Series | None, reason: str) -> None:
        if row is None or row["row"] in used_rows:
            return
        rec = {
            "ecg_id": int(row["ecg_id"]),
            "row": int(row["row"]),
            "label": row["label"],
            "error": row["error"],
            "prob": float(row["prob"]),
            "threshold": float(row["threshold"]),
            "reason": reason,
            "true_labels": row["true_labels"],
        }
        chosen.append(rec)
        used_rows.add(int(row["row"]))

    # 1-2 confident false positives
    for _, row in errors[(errors["error"] == "FP") & (errors["prob"] >= 0.90)].head(2).iterrows():
        add(row, "高置信度误报：模型以接近 1 的概率判为阳性，真值为阴性")

    # 3-4 confident false negatives
    for _, row in errors[(errors["error"] == "FN") & (errors["prob"] <= 0.10)].head(2).iterrows():
        add(row, "高置信度漏报：模型以接近 0 的概率判为阴性，真值为阳性")

    # 5 weakest class by F1 (typically HYP)
    weakest = min(per_label_f1, key=lambda k: per_label_f1[k])
    weak_rows = errors[(errors["label"] == weakest) & (errors["error"] == "FN")]
    if weak_rows.empty:
        weak_rows = errors[errors["label"] == weakest]
    if not weak_rows.empty:
        add(weak_rows.iloc[0], f"最弱类别 {weakest}（F1 最低）上的漏报")

    # 6 a record with documented signal-quality problems
    quality_cols = [c for c in ("baseline_drift", "static_noise", "burst_noise",
                                "electrodes_problems") if c in frame.columns]
    if quality_cols and not errors.empty:
        noisy_ids = frame[frame[quality_cols].notna().any(axis=1)].index.to_numpy()
        noisy_set = set(int(x) for x in noisy_ids)
        noisy_errors = errors[errors["ecg_id"].isin(noisy_set)]
        if not noisy_errors.empty:
            add(noisy_errors.iloc[0],
                "含噪声/电极问题标记的记录：信号质量可能干扰判读")

    # 7 a multi-label case with at least three labels
    multi = errors[errors["n_true_labels"] >= 3]
    if not multi.empty:
        add(multi.iloc[0], "多标签共存（≥3 个标签）记录：标签间相关性导致混淆")

    # Fill up to max_cases with the most severe remaining errors.
    for _, row in errors.iterrows():
        if len(chosen) >= max_cases:
            break
        add(row, "其余高严重度误判")

    return chosen[:max_cases]


def render_cases(
    cases: list[dict],
    frame: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    bundle,
    fig_dir: Path,
) -> None:
    """One 12-lead figure per case, with probabilities annotated."""
    plt = _style()

    for k, case in enumerate(cases, 1):
        ecg_id = case["ecg_id"]
        row = case["row"]
        loc = frame.index.get_loc(ecg_id)
        sig = read_record(bundle.paths[ecg_id])

        fig = plt.figure(figsize=(10.2, 7.6))
        # wspace is explicit: the probability panel's y tick labels (NORM/MI/...)
        # are drawn outside its axes, to the left, and with the default gap they
        # collided with the waveform traces on the panel boundary.
        gs = fig.add_gridspec(3, 6, height_ratios=[1.35, 1.35, 1.0],
                              hspace=0.38, wspace=0.85)

        # left: 12-lead waveform in two stacked panels
        for panel in range(2):
            ax = fig.add_subplot(gs[panel, :4])
            offset = 0.0
            for lead in range(panel * 6, panel * 6 + 6):
                trace = sig[lead]
                ax.plot(np.arange(SIGNAL_LENGTH) / SAMPLING_RATE, trace + offset,
                        lw=0.75, color="#1f2d3d")
                ax.text(-0.25, offset, LEAD_NAMES[lead], ha="right", va="center",
                        fontsize=7.5, color="#57606a")
                offset -= float(np.ptp(trace)) * 1.15 + 0.2
            ax.set_yticks([])
            ax.grid(False)
            ax.set_xlim(-0.6, SIGNAL_LENGTH / SAMPLING_RATE)
            if panel == 1:
                ax.set_xlabel("time (s)")

        # right: probability bars
        ax_bar = fig.add_subplot(gs[:, 4:])
        probs = y_prob[row]
        trues = y_true[row]
        thrs = np.array([case["threshold"] if n == case["label"] else 0.0
                         for n in LABEL_ORDER])
        colors = ["#94a3b8" if t == 0 else LABEL_COLORS[n]
                  for n, t in zip(LABEL_ORDER, trues)]
        ax_bar.barh(np.arange(5), probs, color=colors, height=0.62)
        ax_bar.set_yticks(np.arange(5), LABEL_ORDER)
        ax_bar.set_xlim(0, 1.05)
        ax_bar.invert_yaxis()
        ax_bar.axvline(case["threshold"], ls="--", lw=1.0, color="#D1495B",
                       label=f"threshold {case['threshold']:.2f}")
        for i, (p, t) in enumerate(zip(probs, trues)):
            # "*" instead of U+2714: Microsoft YaHei has no check-mark glyph and
            # matplotlib would emit a missing-glyph warning and draw a tofu box.
            ax_bar.text(min(p + 0.02, 1.0), i, f"{p:.2f}" + (" *" if t else ""),
                        va="center", fontsize=8.5)
        ax_bar.legend(fontsize=7.5, loc="lower right")
        ax_bar.set_title("预测概率（* = 真实标签）", fontsize=8.5)
        ax_bar.grid(axis="y", visible=False)

        report = str(frame.loc[ecg_id].get("report", ""))[:150]
        true_str = case["true_labels"] or "(none)"
        fig.suptitle(
            f"Case {k}: ecg_id {ecg_id} | {case['error']} on {case['label']} "
            f"(p={case['prob']:.2f}, t={case['threshold']:.2f})\n"
            f"truth: {true_str}   |   age {frame.loc[ecg_id].get('age')}, "
            f"sex {frame.loc[ecg_id].get('sex')}",
            fontsize=9.5,
        )

        # Third left-hand row is used for the annotation block instead of leaving
        # it blank: the gridspec already reserves the height for the bar panel,
        # so without this the figure showed a large empty quadrant bottom-left.
        ax_note = fig.add_subplot(gs[2, :4])
        ax_note.axis("off")
        ax_note.text(
            0.0, 1.0,
            f"selection: {case['reason']}\n\nreport: {report}",
            fontsize=7.2, color="#57606a", va="top", ha="left", wrap=True,
        )
        fig.savefig(fig_dir / f"error_case_{k}_ecg{ecg_id}_{case['label']}.png",
                    bbox_inches="tight")
        plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preds", default="outputs/tables/preds_test_resnet1d.npz")
    ap.add_argument("--data", default="data/ptb_xl_1.0.3")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--max-cases", type=int, default=7)
    args = ap.parse_args()

    out = Path(args.out)
    fig_dir, table_dir = out / "figures", out / "tables"

    npz = np.load(args.preds)
    y_true, y_prob = npz["y_true"], npz["y_prob"]
    ecg_ids, thr = npz["ecg_ids"], npz["thresholds"]

    bundle = load_metadata(args.data, cache_csv=out / "cache" / "metadata.csv")
    frame = bundle.frame
    frame = frame.loc[[int(i) for i in ecg_ids]]  # restore test order

    # per-label F1 for the "weakest class" rule
    from sklearn.metrics import f1_score

    per_f1 = {}
    for i, name in enumerate(LABEL_ORDER):
        yhat = (y_prob[:, i] >= thr[i]).astype(int)
        per_f1[name] = float(f1_score(y_true[:, i], yhat, zero_division=0))

    errors = build_error_table(frame, y_true, y_prob, thr, ecg_ids)
    errors.to_csv(table_dir / "error_cases_all.csv", index=False)
    print(f"[error] {len(errors)} label-level errors over {y_true.shape[0]} test records")

    cases = select_cases(errors, frame, y_true, y_prob, ecg_ids, per_f1, args.max_cases)
    for c in cases:
        c["n_true_labels"] = int(y_true[c["row"]].sum())

    pd.DataFrame(cases).to_csv(table_dir / "error_cases_selected.csv", index=False)
    render_cases(cases, frame, y_true, y_prob, bundle, fig_dir)

    # aggregate diagnostics that feed the discussion section
    diagnostics = {
        "n_test": int(y_true.shape[0]),
        "n_label_errors": int(len(errors)),
        "n_record_errors": int(errors["ecg_id"].nunique()),
        "record_error_rate": float(errors["ecg_id"].nunique() / y_true.shape[0]),
        "fp": int((errors["error"] == "FP").sum()) if not errors.empty else 0,
        "fn": int((errors["error"] == "FN").sum()) if not errors.empty else 0,
        "per_label_f1": per_f1,
        "weakest_label": min(per_f1, key=lambda k: per_f1[k]),
        "error_by_label": (
            errors.groupby(["label", "error"]).size().unstack(fill_value=0).to_dict("index")
            if not errors.empty else {}
        ),
    }
    from .utils import save_json

    save_json(diagnostics, table_dir / "error_diagnostics.json")
    print(f"[error] selected {len(cases)} cases -> {fig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
