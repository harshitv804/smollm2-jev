"""Training and validation loop for the SmolLM2-135M decision model."""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any

from safetensors.torch import save_file
import torch
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

from config import ExperimentConfig
from dataloader import build_dataloader
from head import JointSchemaHead, decision_distill_loss
from lora import apply_lora, save_lora


def cosine_lr_multiplier(step: int, warmup_steps: int, total_steps: int) -> float:
    if step < warmup_steps:
        return (step + 1) / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def forward_batch(
    backbone: torch.nn.Module,
    head: JointSchemaHead,
    batch: dict[str, Any],
    device: torch.device,
    brier_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    input_ids = batch["input_ids"].to(device, non_blocking=True)
    attention_mask = batch["attention_mask"].to(device, non_blocking=True)

    with torch.amp.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=(device.type == "cuda"),
    ):
        hidden_states = backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).last_hidden_state

        batch_logits = head(
            hidden_states=hidden_states,
            input_ids=input_ids,
            attention_mask=attention_mask,
            records=batch["records"],
            token_embedding_weight=backbone.embed_tokens.weight,
        )

    return decision_distill_loss(batch_logits, batch["records"], brier_weight=brier_weight)


@torch.no_grad()
def evaluate(
    backbone: torch.nn.Module,
    head: JointSchemaHead,
    val_loader: DataLoader,
    device: torch.device,
    brier_weight: float = 1.0,
) -> dict[str, float]:
    backbone.eval()
    head.eval()

    totals = {"loss": 0.0, "soft_ce": 0.0, "brier": 0.0, "acc": 0.0}
    num_batches = 0

    for batch in val_loader:
        _, metrics = forward_batch(backbone, head, batch, device, brier_weight)
        for key in totals:
            totals[key] += metrics[key]
        num_batches += 1

    backbone.train()
    head.train()
    return {key: val / max(num_batches, 1) for key, val in totals.items()}


def train(cfg: ExperimentConfig) -> None:
    torch.manual_seed(cfg.train.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    print(f"Device: {device} | dtype: {dtype}")

    backbone_path = Path(cfg.train.backbone_dir)
    tokenizer = AutoTokenizer.from_pretrained(backbone_path)
    backbone = AutoModel.from_pretrained(
        backbone_path,
        dtype=dtype,
        attn_implementation="sdpa",
        use_kernels=False,
    ).to(device)
    backbone.config.use_cache = False
    backbone.activation_checkpointing_enable()

    lora_stats = apply_lora(backbone, cfg.lora)
    head = JointSchemaHead(backbone.config.hidden_size, cfg.head).to(device=device, dtype=dtype)
    print(
        f"Backbone total: {lora_stats['total_backbone_params']:,} | "
        f"Trainable LoRA: {lora_stats['trainable_lora_params']:,} | "
        f"Trainable Head: {sum(p.numel() for p in head.parameters()):,}"
    )

    train_loader = build_dataloader(
        tokenizer=tokenizer,
        data_cfg=cfg.data,
        split=cfg.data.train_split,
        is_train=True,
        seed=cfg.train.seed,
    )
    val_loader = build_dataloader(
        tokenizer=tokenizer,
        data_cfg=cfg.data,
        split=cfg.data.val_split,
        is_train=False,
        seed=cfg.train.seed,
        max_examples=cfg.data.eval_examples,
    )

    lora_a_params: list[torch.nn.Parameter] = []
    lora_b_params: list[torch.nn.Parameter] = []
    for name, param in backbone.named_parameters():
        if not param.requires_grad:
            continue
        if name.endswith("lora_down.weight"):
            lora_a_params.append(param)
        else:
            lora_b_params.append(param)

    trainable_params = lora_a_params + lora_b_params + list(head.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": lora_a_params, "lr": cfg.train.lora_a_lr, "weight_decay": cfg.train.weight_decay},
            {"params": lora_b_params, "lr": cfg.train.lora_b_lr, "weight_decay": cfg.train.weight_decay},
            {"params": head.parameters(), "lr": cfg.train.head_lr, "weight_decay": cfg.train.weight_decay},
        ]
    )
    warmup_steps = max(1, int(cfg.train.warmup_ratio * cfg.train.max_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: cosine_lr_multiplier(step, warmup_steps, cfg.train.max_steps),
    )

    backbone.train()
    head.train()
    optimizer.zero_grad(set_to_none=True)
    train_iter = iter(train_loader)
    start_time = time.time()

    for step in range(1, cfg.train.max_steps + 1):
        accum = {"loss": 0.0, "soft_ce": 0.0, "brier": 0.0, "acc": 0.0}

        for _ in range(cfg.train.grad_accum_steps):
            loss, metrics = forward_batch(
                backbone, head, next(train_iter), device, cfg.train.brier_weight
            )
            (loss / cfg.train.grad_accum_steps).backward()
            for key in accum:
                accum[key] += metrics[key] / cfg.train.grad_accum_steps

        torch.nn.utils.clip_grad_norm_(
            trainable_params,
            max_norm=cfg.train.max_grad_norm,
        )
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        if step == 1 or step % cfg.train.log_every == 0 or step == cfg.train.max_steps:
            elapsed = time.time() - start_time
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
            print(
                f"step {step:4d}/{cfg.train.max_steps} | "
                f"loss={accum['loss']:.4f} (ce={accum['soft_ce']:.4f}, brier={accum['brier']:.4f}) | "
                f"acc={accum['acc']:.2%} | vram={peak_mb:.0f}MB | {elapsed:.1f}s"
            )

        if step % cfg.train.eval_every == 0 or step == cfg.train.max_steps:
            val = evaluate(backbone, head, val_loader, device, cfg.train.brier_weight)
            print(
                f"  [VAL step {step}] loss={val['loss']:.4f} | "
                f"ce={val['soft_ce']:.4f} | brier={val['brier']:.4f} | acc={val['acc']:.2%}"
            )

    out_dir = Path(cfg.train.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_lora(backbone, out_dir / "lora_adapters.safetensors")
    save_file(
        {name: param.detach().cpu() for name, param in head.state_dict().items()},
        str(out_dir / "joint_head.safetensors"),
    )
    cfg.save_json(out_dir / "experiment_config.json")
    print(f"\nSaved checkpoint to: {out_dir.resolve()}")


if __name__ == "__main__":
    train(ExperimentConfig())
