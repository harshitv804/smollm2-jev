"""Pure PyTorch LoRA adapters for SmolLM2-135M."""

from __future__ import annotations

import math
from pathlib import Path

from safetensors.torch import load_file, save_file
import torch
import torch.nn as nn

from config import LoRAConfig


class LoRALinear(nn.Module):
    """Frozen linear layer with a trainable low-rank residual branch."""

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int,
        alpha: float,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.base_linear = base_linear
        self.scaling = alpha / rank

        for param in self.base_linear.parameters():
            param.requires_grad = False

        device = base_linear.weight.device
        dtype = base_linear.weight.dtype

        self.lora_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.lora_down = nn.Linear(base_linear.in_features, rank, bias=False, device=device, dtype=dtype)
        self.lora_up = nn.Linear(rank, base_linear.out_features, bias=False, device=device, dtype=dtype)

        nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_linear(x) + self.lora_up(self.lora_down(self.lora_dropout(x))) * self.scaling


def apply_lora(backbone: nn.Module, cfg: LoRAConfig) -> dict[str, int]:
    """Freeze backbone and wrap target linear projections with LoRA."""
    target_set = set(cfg.target_modules)

    for param in backbone.parameters():
        param.requires_grad = False

    for layer in backbone.layers:
        for parent_name in ("self_attn", "mlp"):
            parent = getattr(layer, parent_name)
            for child_name, child in list(parent.named_children()):
                if child_name in target_set and isinstance(child, nn.Linear):
                    setattr(
                        parent,
                        child_name,
                        LoRALinear(child, rank=cfg.rank, alpha=cfg.alpha, dropout=cfg.dropout),
                    )

    return {
        "total_backbone_params": sum(p.numel() for p in backbone.parameters()),
        "trainable_lora_params": sum(p.numel() for p in backbone.parameters() if p.requires_grad),
    }


def save_lora(backbone: nn.Module, save_path: Path) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    trainable_state = {
        name: param.detach().cpu()
        for name, param in backbone.named_parameters()
        if param.requires_grad
    }
    save_file(trainable_state, str(save_path))


def load_lora(backbone: nn.Module, load_path: Path) -> None:
    weights = load_file(str(load_path))
    _, unexpected = backbone.load_state_dict(weights, strict=False)
    if unexpected:
        raise ValueError(f"Unexpected keys in LoRA checkpoint: {unexpected}")
