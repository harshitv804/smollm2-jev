"""Configuration dataclasses for the SmolLM2-135M decision model."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path


@dataclass
class DataConfig:
    dataset_name: str = "SargeDev/jev-distill-corpus-v3"
    train_split: str = "train"
    val_split: str = "validation"
    max_length: int = 1024
    batch_size: int = 4
    eval_batch_size: int = 4
    eval_examples: int = 128
    shuffle_options_train: bool = True
    num_workers: int = 0  # Windows streaming datasets require 0 workers


@dataclass
class LoRAConfig:
    rank: int = 64
    alpha: float = 128.0
    dropout: float = 0.05
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )


@dataclass
class HeadConfig:
    width: int = 512
    routing_layers: int = 2
    reasoning_layers: int = 3
    num_heads: int = 8
    ffn_dim: int = 1536
    dropout: float = 0.1


@dataclass
class TrainConfig:
    backbone_dir: str = "smollm2-135m-instruct-backbone"
    output_dir: str = "checkpoints/smollm2-decision"
    max_steps: int = 500
    grad_accum_steps: int = 4
    lora_a_lr: float = 5e-5  # Lower LoRA+ learning rate for lora_down.
    lora_b_lr: float = 2e-4  # Higher LoRA+ learning rate for lora_up.
    head_lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    brier_weight: float = 1.0
    log_every: int = 10
    eval_every: int = 100
    seed: int = 42


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    head: HeadConfig = field(default_factory=HeadConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
