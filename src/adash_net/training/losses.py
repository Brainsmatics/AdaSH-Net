from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F


def mse_patch_loss(model: torch.nn.Module, inputs: torch.Tensor, targets: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Ordinary MSE loss over all SH channels and all voxels in the patch."""
    predictions = model(inputs)
    loss = F.mse_loss(predictions, targets, reduction="mean")
    return loss, {"loss_total": loss.detach(), "mse": loss.detach()}
