# losses/huber.py
import torch
import torch.nn as nn


class HuberLoss(nn.Module):
    def __init__(self, delta=1.0, reduction="mean"):
        super(HuberLoss, self).__init__()
        self.delta = delta
        self.reduction = reduction

    def forward(self, y_pred, y_true):
        # ensure same dtype/device
        y_true = y_true.type_as(y_pred)

        error = torch.abs(y_pred - y_true)

        loss = torch.where(
            error <= self.delta,
            0.5 * error ** 2,                         # L2 for small errors
            self.delta * (error - 0.5 * self.delta)   # L1 for large errors
        )

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss
