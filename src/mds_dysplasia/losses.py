"""Loss functions for imbalanced multi-output dysplasia regression and classification."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedPowerLoss(nn.Module):
    """Weighted mean power loss (quartic by default, exponent=4) from Mori et al. (2020).

    Penalizes large grade discrepancies (e.g. DG0 vs DG3) more strongly than MSE,
    while up-weighting the focused dysplasia channel (`target_idx`) by `target_weight`.
    """

    def __init__(
        self,
        num_outputs: int = 34,
        target_idx: int | None = 13,
        target_weight: float = 10.0,
        exponent: float = 4.0,
    ) -> None:
        super().__init__()
        weights = torch.ones(num_outputs, dtype=torch.float32)
        if target_idx is not None and 0 <= target_idx < num_outputs:
            weights[target_idx] = float(target_weight)
        self.register_buffer("weights", weights)
        self.exponent = float(exponent)

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        diff = torch.abs(preds - targets).pow(self.exponent)
        return torch.mean(diff * self.weights)


class MultiLabelFocalLoss(nn.Module):
    """Binary focal loss across multi-label logits."""

    def __init__(self, gamma: float = 2.0) -> None:
        super().__init__()
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets.float(), reduction="none")
        probs = torch.sigmoid(logits)
        p_t = targets.float() * probs + (1.0 - targets.float()) * (1.0 - probs)
        loss = ((1.0 - p_t).pow(self.gamma)) * bce
        return loss.mean()


class MultiClassFocalLoss(nn.Module):
    """Multi-class focal loss for 4-lineage classification."""

    def __init__(self, gamma: float = 2.0) -> None:
        super().__init__()
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        target_log_p = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        target_p = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        loss = -((1.0 - target_p).pow(self.gamma)) * target_log_p
        return loss.mean()


def build_loss(
    loss_name: str,
    task: str = "regression",
    num_outputs: int = 34,
    target_idx: int | None = 13,
    target_weight: float = 10.0,
    exponent: float = 4.0,
) -> nn.Module:
    """Factory for loss functions supporting paper defaults and ablations."""
    name = loss_name.lower()
    if task == "lineage4":
        if name == "focal":
            return MultiClassFocalLoss()
        return nn.CrossEntropyLoss()

    if task == "multilabel":
        if name == "focal":
            return MultiLabelFocalLoss()
        return nn.BCEWithLogitsLoss()

    # Default multi-output regression task
    if name in {"quartic", "power", "rmse"}:
        return WeightedPowerLoss(
            num_outputs=num_outputs,
            target_idx=target_idx,
            target_weight=target_weight,
            exponent=exponent,
        )
    if name == "mse":
        return WeightedPowerLoss(
            num_outputs=num_outputs,
            target_idx=target_idx,
            target_weight=target_weight,
            exponent=2.0,
        )
    raise ValueError(f"Unsupported loss {loss_name!r} for task {task!r}.")
