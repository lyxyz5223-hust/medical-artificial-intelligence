"""Quantify how often the PTB-XL superclass label and the free-text report disagree.

The report's error-analysis chapter leans on a handful of cases where the model
"wrongly" fires or stays silent.  Several of them turn out to be records whose
``scp_codes`` say one thing while the cardiologist's narrative says another, so
before blaming the model it is worth measuring how common that mismatch is on
the test fold itself.

Run:  python scripts/docs_builder/label_noise_probe.py
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "ptb_xl_1.0.3"
SUPER = ("NORM", "MI", "STTC", "CD", "HYP")

# Wording the cardiologist uses when the finding is *not* asserted.  Mixed
# German/Swedish/English because PTB-XL reports were dictated in all three.
HEDGE = re.compile(
    r"b[öo]r [öo]verv|nicht auszuschliessen|m[öo]glich|auszuschliessen|"
    r"possible|suspect|overv[äa]g|fraglich|verdacht|should be (?:considered|excluded)|"
    r"kann nicht ausgeschlossen",
    re.IGNORECASE,
)
INFARCT = re.compile(r"infarkt|infarction|\bimi\b|\basmi\b", re.IGNORECASE)


def load() -> pd.DataFrame:
    db = pd.read_csv(DATA / "ptbxl_database.csv", index_col="ecg_id", encoding="utf-8")
    scp = pd.read_csv(DATA / "scp_statements.csv", index_col=0)
    diag = scp[scp["diagnostic"] == 1]
    code2class = {
        str(k): str(v)
        for k, v in diag["diagnostic_class"].dropna().items()
        if str(v) in SUPER
    }
    db["codes"] = db["scp_codes"].apply(
        lambda s: ast.literal_eval(s) if isinstance(s, str) else {}
    )
    db["labels"] = db["codes"].apply(lambda d: {code2class[k] for k in d if k in code2class})
    db["n_labels"] = db["labels"].apply(len)
    return db[db["n_labels"] > 0]


def main() -> int:
    db = load()
    test = db[db["strat_fold"] == 10]
    n = len(test)
    text = test["report"].fillna("").str.lower()

    print(f"test records with >=1 diagnostic label: {n}")

    mi_neg = ~test["labels"].apply(lambda s: "MI" in s)
    mentions = text.str.contains(INFARCT)
    sub = test[mi_neg & mentions]
    hedged = sub["report"].fillna("").str.contains(HEDGE)
    print(
        f"MI-negative but narrative mentions infarction: {len(sub)} "
        f"({len(sub) / n:.2%} of test)"
    )
    print(f"  hedged ('possible' / 'cannot exclude'): {int(hedged.sum())}")
    print(f"  assertive: {int((~hedged).sum())}")

    low_likelihood = sum(
        1
        for d in test["codes"]
        if any(v < 100 for k, v in d.items() if k in SUPER or k in set())
    )
    print(f"records carrying a diagnostic code at likelihood < 100: {low_likelihood}")

    # NORM and an abnormal class asserted on the same record is the sharpest
    # internal contradiction the label scheme allows.
    both = test[
        test["labels"].apply(lambda s: "NORM" in s and len(s - {"NORM"}) > 0)
    ]
    print(
        f"NORM + at least one abnormal superclass on the same record: "
        f"{len(both)} ({len(both) / n:.2%})"
    )

    # How many of the 7 hand-picked error cases carry a contradicted label?
    sel = pd.read_csv(ROOT / "outputs" / "tables" / "error_cases_selected.csv")
    print("\nselected error cases whose own narrative contradicts the label:")
    for eid in sel["ecg_id"]:
        row = db.loc[eid]
        rep = str(row["report"])
        codes = {k: v for k, v in row["codes"].items() if v > 0}
        print(f"  {eid}: {row['labels']} | codes={codes} | {rep[:90]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
