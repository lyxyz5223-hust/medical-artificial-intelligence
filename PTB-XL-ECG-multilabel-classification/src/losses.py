"""Loss functions for multi-label ECG classification."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiLabelBCELoss(nn.Module):
    """Binary cross-entropy over 5 independent labels, summed then batch-averaged.

    .. math::
        L = -\\frac{1}{B}\\sum_{b}\\sum_{c}
             \\big[y_{bc}\\log\\sigma(z_{bc}) + (1-y_{bc})\\log(1-\\sigma(z_{bc}))\\big]

    ``pos_weight`` implements the class-weight ablation (E3): each label's
    positive term is scaled by ``N_neg / N_pos``, computed on train data only.
    """

    def __init__(
        self,
        pos_weight: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.register_buffer("pos_weight", pos_weight if pos_weight is not None else None)
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.label_smoothing > 0:
            targets = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing
        return F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight, reduction="mean"
        )


class FocalLoss(nn.Module):
    """Focal BCE, kept as an optional ablation (not used in the main results).

    ``alpha`` balances positives/negatives, ``gamma`` down-weights easy
    examples.  Provided so the report can state the alternative honestly if the
    ablation was attempted.
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0,
                 pos_weight: torch.Tensor | None = None) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.register_buffer("pos_weight", pos_weight if pos_weight is not None else None)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight, reduction="none"
        )
        p = torch.sigmoid(logits)
        p_t = p * targets + (1 - p) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        loss = alpha_t * (1 - p_t).pow(self.gamma) * bce
        return loss.mean()


LOSS_REGISTRY = {
    "bce": MultiLabelBCELoss,
    "focal": FocalLoss,
}


def build_loss(name: str = "bce", **kwargs) -> nn.Module:
    if name not in LOSS_REGISTRY:
        raise KeyError(f"unknown loss '{name}'; available: {sorted(LOSS_REGISTRY)}")
    return LOSS_REGISTRY[name](**kwargs)
