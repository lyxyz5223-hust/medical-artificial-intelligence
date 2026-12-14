"""Fixed label definitions for the PTB-XL five-superclass task.

``LABEL_ORDER`` is the single source of truth for the entire project: data
loading, metrics, figures, the Word report and the PPT all import it from here.
Never re-declare the order anywhere else.

The assignment (任务书 §三) defines the mapping rule:
    use SCP codes from ``scp_codes``, keep rows of ``scp_statements.csv`` whose
    ``diagnostic`` flag is 1, and map them to their ``diagnostic_class``.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# The one and only label order. NORM / MI / STTC / CD / HYP.
# ---------------------------------------------------------------------------
LABEL_ORDER: tuple[str, ...] = ("NORM", "MI", "STTC", "CD", "HYP")
NUM_LABELS: int = len(LABEL_ORDER)

LABEL_DESCRIPTIONS: dict[str, str] = {
    "NORM": "正常心电图 (Normal ECG)",
    "MI": "心肌梗死 (Myocardial Infarction)",
    "STTC": "ST/T 改变 (ST-T Change)",
    "CD": "传导异常 (Conduction Disturbance)",
    "HYP": "肥厚相关异常 (Hypertrophy)",
}

LABEL_COLORS: dict[str, str] = {
    "NORM": "#2E86AB",
    "MI": "#D1495B",
    "STTC": "#EDAE49",
    "CD": "#00798C",
    "HYP": "#6A4C93",
}


def load_scp_statements(path: str) -> pd.DataFrame:
    """Load ``scp_statements.csv`` indexed by SCP code."""
    scp = pd.read_csv(path, index_col=0)
    return scp


def build_code_to_class(scp: pd.DataFrame) -> dict[str, str]:
    """Map each diagnostic SCP code to its superclass.

    Only rows with ``diagnostic == 1`` participate, exactly as the task book
    specifies.  The resulting dict has 44 entries for PTB-XL v1.0.3.
    """
    if "diagnostic" not in scp.columns or "diagnostic_class" not in scp.columns:
        raise KeyError("scp_statements.csv must contain 'diagnostic' and 'diagnostic_class'")
    diag = scp[scp["diagnostic"] == 1]
    mapping: dict[str, str] = {}
    for code, row in diag.iterrows():
        cls = row["diagnostic_class"]
        if pd.isna(cls):
            continue
        if cls not in LABEL_ORDER:
            continue
        mapping[str(code)] = str(cls)
    return mapping


def parse_scp_codes(raw: str | Mapping[str, float]) -> dict[str, float]:
    """Parse the ``scp_codes`` column (a dict literal stored as text)."""
    if isinstance(raw, Mapping):
        return {str(k): float(v) for k, v in raw.items()}
    if not isinstance(raw, str) or not raw.strip():
        return {}
    parsed = ast.literal_eval(raw)
    return {str(k): float(v) for k, v in parsed.items()}


def codes_to_multihot(codes: Iterable[str], code2class: Mapping[str, str]) -> np.ndarray:
    """Convert an iterable of SCP codes into a 5-dim multi-hot vector.

    A record with several MI sub-codes (e.g. ``AMI`` and ``LMI``) gets a single
    MI positive: superclass aggregation is an OR over member codes.
    """
    y = np.zeros(NUM_LABELS, dtype=np.float32)
    for code in codes:
        cls = code2class.get(str(code))
        if cls is not None:
            y[LABEL_ORDER.index(cls)] = 1.0
    return y


def build_labels(
    database: pd.DataFrame,
    scp: pd.DataFrame,
    drop_unlabelled: bool = True,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Build the ``(N, 5)`` label matrix for the whole database.

    Parameters
    ----------
    database : pd.DataFrame
        ``ptbxl_database.csv`` indexed by ``ecg_id``.
    scp : pd.DataFrame
        ``scp_statements.csv`` indexed by SCP code.
    drop_unlabelled : bool
        PTB-XL has 411 records whose SCP codes are all non-diagnostic (rhythm or
        form statements only, e.g. ``SR``).  Keeping them would encode "no
        diagnostic statement" as "all five classes negative", i.e. inject label
        noise.  The default drops them; the report documents the choice and the
        code can reproduce the alternative with ``--keep-unlabelled``.

    Returns
    -------
    (database_used, Y) where ``Y`` has shape ``(N, 5)`` and column order
    ``LABEL_ORDER``.
    """
    code2class = build_code_to_class(scp)
    db = database.copy()
    db["scp_codes_dict"] = db["scp_codes"].apply(parse_scp_codes)

    Y = np.stack(
        [codes_to_multihot(d.keys(), code2class) for d in db["scp_codes_dict"]]
    ).astype(np.float32)

    db["n_labels"] = Y.sum(axis=1).astype(int)
    for i, name in enumerate(LABEL_ORDER):
        db[f"label_{name}"] = Y[:, i].astype(int)

    if drop_unlabelled:
        keep = db["n_labels"] > 0
        db = db.loc[keep]
        Y = Y[keep.values]

    return db, Y


def label_matrix_from_frame(db: pd.DataFrame) -> np.ndarray:
    """Reconstruct ``Y`` from the ``label_*`` columns of a processed frame."""
    cols = [f"label_{name}" for name in LABEL_ORDER]
    return db[cols].to_numpy(dtype=np.float32)


def summarise_label_stats(Y: np.ndarray) -> pd.DataFrame:
    """Per-label positive counts, negatives and imbalance ratio."""
    n = Y.shape[0]
    rows = []
    for i, name in enumerate(LABEL_ORDER):
        pos = int(Y[:, i].sum())
        neg = n - pos
        rows.append(
            {
                "label": name,
                "description": LABEL_DESCRIPTIONS[name],
                "positives": pos,
                "negatives": neg,
                "positive_rate": pos / n,
                "neg_pos_ratio": neg / pos if pos else float("inf"),
            }
        )
    return pd.DataFrame(rows)
