"""PTB-XL five-superclass multi-label ECG classification.

Package layout
--------------
labels    fixed label order, SCP-code -> superclass mapping, label matrix
data      metadata, splits, waveform reading, normalisation, augmentation
models    ResNet1D (main), CNNLSTM, MLPFlat (baselines)
losses    BCE with optional class weights; focal variant
metrics   per-label and macro/micro AUROC/AUPRC/P/R/F1, threshold tuning
train     training loop with validation-only model selection
evaluate  validation threshold freezing, test scoring, figures
eda       dataset exploration figures and tables
error_analysis  misclassification panel
report    Word report and PPT generation from the result tables

The label order ``LABEL_ORDER = ("NORM", "MI", "STTC", "CD", "HYP")`` is defined
once in :mod:`src.labels` and imported everywhere else.
"""

from __future__ import annotations

__version__ = "1.0.0"

from .labels import LABEL_ORDER, NUM_LABELS

__all__ = ["LABEL_ORDER", "NUM_LABELS", "__version__"]
