"""Consolidate every measured number into one fact sheet.

The report, the slides and the README must all quote the same values, so this
script is the single source of truth: it reads the JSON/CSV artefacts produced
by training, evaluation, EDA and error analysis and prints them as tables that
can be transcribed into the deliverables.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"
LOG = ROOT / "outputs" / "logs"
LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]


def js(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def rule(title: str) -> None:
    print("\n" + "=" * 76)
    print(title)
    print("=" * 76)


# ---------------------------------------------------------------- training
rule("1. TRAINING CONFIG + CURVE ENDPOINTS")
rows = []
for p in sorted(TAB.glob("train_*.json")):
    d = js(p)
    hist = js(LOG / f"{d['name']}_history.json").get("history", [])
    last = hist[-1] if hist else {}
    rows.append({
        "E": d["experiment_id"],
        "model": d["name"],
        "params_M": d["params_m"],
        "best_ep": d["best_epoch"],
        "epochs": d["epochs_run"],
        "sec": round(d["train_seconds"], 1),
        "val_mAUC": round(d["val_macro_auroc"], 4),
        "val_mAP": round(d["val_macro_auprc"], 4),
        "val_mF1@.5": round(d["val_macro_f1_at_0.5"], 4),
        "final_train_loss": round(last.get("train_loss", float("nan")), 4),
        "posw": d["use_pos_weight"],
        "aug": d["use_augmentation"],
        "ls": d["label_smoothing"],
        "lr": d["lr"],
        "bs": d["batch_size"],
    })
tr = pd.DataFrame(rows).sort_values("E")
print(tr.to_string(index=False))
print("\nsplits:", js(TAB / "train_resnet1d.json")["splits"])

rule("1b. FULL HISTORY — resnet1d (overfitting evidence)")
h = js(LOG / "resnet1d_history.json")["history"]
print(f"{'ep':>3}{'train_loss':>12}{'val_mAUC':>10}{'val_mAP':>10}{'val_mF1':>10}{'sec':>7}")
for r in h:
    print(f"{r['epoch']:>3}{r['train_loss']:>12.4f}{r['val_macro_auroc']:>10.4f}"
          f"{r['val_macro_auprc']:>10.4f}{r['val_macro_f1_at_0.5']:>10.4f}"
          f"{r['seconds']:>7.1f}")

for name in ("resnet1d_aug", "resnet1d_posw", "cnn_lstm", "mlp_flat"):
    h = js(LOG / f"{name}_history.json")["history"]
    best = max(h, key=lambda r: r["val_macro_auroc"])
    print(f"\n{name}: ran {len(h)} eps, best ep{best['epoch']} "
          f"mAUC={best['val_macro_auroc']:.4f} mAP={best['val_macro_auprc']:.4f}")

# --------------------------------------------------------------- evaluation
rule("2. TEST SET — macro/micro (per-label thresholds selected on val)")
ev = sorted(js(TAB / "all_eval_results.json")["models"],
            key=lambda m: -m["test"]["per_label"]["macro_auroc"])
hdr = (f"{'model':<14}{'Mpar':>6}{'mAUC':>8}{'mAP':>8}{'mP':>8}{'mR':>8}{'mF1':>8}"
       f"{'miAUC':>8}{'miAP':>8}{'miF1':>8}")
print(hdr)
print("-" * len(hdr))
for m in ev:
    t = m["test"]["per_label"]
    print(f"{m['name']:<14}{m['params_m']:>6.3f}"
          f"{t['macro_auroc']:>8.4f}{t['macro_auprc']:>8.4f}"
          f"{t['macro_precision']:>8.4f}{t['macro_recall']:>8.4f}"
          f"{t['macro_f1']:>8.4f}{t['micro_auroc']:>8.4f}"
          f"{t['micro_auprc']:>8.4f}{t['micro_f1']:>8.4f}")

print("\nthresholds (per-label / global) and best epoch:")
for m in ev:
    print(f"  {m['name']:<14}{m['thresholds']['per_label']}  "
          f"global={m['thresholds']['global']}  best_ep={m['best_epoch']}")

print("\nthreshold scheme ablation (test macro-F1): per_label vs global vs fixed 0.5")
for m in ev:
    t = m["test"]
    print(f"  {m['name']:<14} per_label={t['per_label']['macro_f1']:.4f}  "
          f"global={t['global']['macro_f1']:.4f}  "
          f"fixed0.5={t['fixed_0.5']['macro_f1']:.4f}")

rule("3. TEST PER-LABEL (from metrics_test_*.csv, scheme=per_label)")
for m in [x["name"] for x in ev]:
    df = pd.read_csv(TAB / f"metrics_test_{m}.csv")
    df = df[df["scheme"] == "per_label"]
    print(f"\n## {m}")
    print(df[["label", "auroc", "auprc", "precision", "recall", "f1",
              "support", "threshold"]].round(4).to_string(index=False))

rule("4. VAL PER-LABEL (resnet1d_aug, for the val/test comparison)")
df = pd.read_csv(TAB / "metrics_val_resnet1d_aug.csv")
print(df.round(4).to_string(index=False))

# ---------------------------------------------------------------------- EDA
rule("5. EDA SUMMARY")
print(json.dumps(js(TAB / "eda_summary.json"), ensure_ascii=False, indent=2)[:2600])

rule("6. ERROR ANALYSIS")
print(json.dumps(js(TAB / "error_diagnostics.json"), ensure_ascii=False,
                 indent=2)[:1400])
print("\nselected cases (error_cases_selected.csv):")
print(pd.read_csv(TAB / "error_cases_selected.csv").to_string(index=False))

rule("7. ENVIRONMENT")
env = js(LOG / "resnet1d_env.json")
print(json.dumps(env, ensure_ascii=False, indent=2)[:1200])
