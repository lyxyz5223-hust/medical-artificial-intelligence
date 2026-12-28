"""Test whether high-confidence model errors are enriched for label/text conflicts.

The report claims that "model is certain, label says otherwise" is a useful
queue for label review.  That claim is only credible if the conflict rate among
high-confidence errors is above the base rate in the same test fold.  This
script measures both rates for the MI superclass on the E2 predictions.

Definitions
-----------
conflict record : the reference label excludes MI, but the cardiologist's free
                  text does mention infarction (``infarkt`` / ``infarction`` /
                  ``IMI`` / ``ASMI``).  Under the label the model is wrong; under
                  the text the model is right, so this is a *suspected* label
                  error rather than a model error.

Run:  python scripts/docs_builder/check_error_enrichment.py
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "ptb_xl_1.0.3"
SUPER = ("NORM", "MI", "STTC", "CD", "HYP")
INFARCT = re.compile(r"infarkt|infarction|\bimi\b|\basmi\b", re.IGNORECASE)


def label_sets(db: pd.DataFrame) -> dict[int, set[str]]:
    scp = pd.read_csv(DATA / "scp_statements.csv", index_col=0)
    diag = scp[scp["diagnostic"] == 1]
    c2c = {
        str(k): str(v)
        for k, v in diag["diagnostic_class"].dropna().items()
        if str(v) in SUPER
    }
    out: dict[int, set[str]] = {}
    for eid, raw in db["scp_codes"].items():
        codes = ast.literal_eval(raw) if isinstance(raw, str) else {}
        out[int(eid)] = {c2c[k] for k in codes if k in c2c}
    return out


def main() -> int:
    db = pd.read_csv(DATA / "ptbxl_database.csv", index_col="ecg_id", encoding="utf-8")
    labels = label_sets(db)
    test = db[db["strat_fold"] == 10].copy()
    keep = np.array([len(labels[int(i)]) > 0 for i in test.index])
    test = test.loc[keep]
    test["has_mi"] = [("MI" in labels[int(i)]) for i in test.index]
    test["mentions_mi"] = (
        test["report"].fillna("").str.contains(INFARCT).to_numpy()
    )
    n_test = len(test)

    base = test[(~test["has_mi"]) & test["mentions_mi"]]
    print(f"test records (>=1 diagnostic label): {n_test}")
    print(
        f"base rate  : label excludes MI but text mentions it: "
        f"{len(base)}/{n_test} = {len(base) / n_test:.3%}"
    )

    cases = pd.read_csv(ROOT / "outputs" / "tables" / "error_cases_all.csv")
    cases["mentions_mi"] = [
        bool(test.loc[eid, "mentions_mi"]) if eid in test.index else False
        for eid in cases["ecg_id"]
    ]

    # All MI false positives: how many look like label errors?
    fp = cases[(cases["label"] == "MI") & (cases["error"] == "FP")]
    print(f"\nMI false positives: {len(fp)}")
    conf = fp[fp["mentions_mi"]]
    print(
        f"  of which the text mentions infarction: {len(conf)} "
        f"({len(conf) / len(fp):.2%})"
    )

    for cut in (0.8, 0.9, 0.95):
        hi = fp[fp["prob"] >= cut]
        if len(hi) == 0:
            continue
        hc = hi[hi["mentions_mi"]]
        print(
            f"  prob >= {cut}: {len(hi):4d} FP, {len(hc):3d} with infarct text "
            f"= {len(hc) / len(hi):.1%}  "
            f"-> enrichment vs base rate {len(hc) / len(hi) / (len(base) / n_test):.1f}x"
        )

    # The same question for the whole error list, not just MI.
    print(f"\nall {len(cases)} label errors with a like-for-like text check is"
          " only meaningful per label, so the MI slice above is the honest test.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
