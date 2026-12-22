# AGENTS.md

## Project Overview

A minimal, readable PyTorch implementation of a **Clef / Jev-style Decision Model** built on a headless `HuggingFaceTB/SmolLM2-135M-Instruct` backbone (`LlamaModel`, `hidden_size=576`, no `lm_head`).

Instead of generating tokens autoregressively, the model runs a **single prefill forward pass** (`use_cache=False`) over `STATE + SCHEMA FIELDS` and scores every allowed option (`noul`, `choice`, `score`) simultaneously into calibrated probabilities.

## Architecture & File Map

| File | Responsibility |
|---|---|
| `prepare_backbone.py` | Downloads `HuggingFaceTB/SmolLM2-135M-Instruct` without `lm_head`, saves headless `LlamaModel` + tokenizer to `smollm2-135m-instruct-backbone/`, and verifies numerical equivalence (`max_abs_diff == 0.0`). |
| `config.py` | Dataclass configs (`DataConfig`, `LoRAConfig`, `HeadConfig`, `TrainConfig`, `ExperimentConfig`). No CLI flags—edit defaults here or pass a custom `ExperimentConfig` to `train(cfg)`. |
| `encoder.py` | Serializes `{state, questions}` into SmolLM2 ChatML token IDs chunk-by-chunk, recording exact `(start, end)` token spans for each question and option. Shuffles `choice`/`noul` options alongside soft targets during training; keeps `score` ordered. |
| `dataloader.py` | Streams `SargeDev/jev-distill-corpus-v3` via `JevDecisionDataset(IterableDataset)`, right-pads batches via `collate_records` (preserving span indices), and builds PyTorch `DataLoader`s. |
| `lora.py` | Pure PyTorch LoRA (`LoRALinear`, `apply_lora`, `save_lora`, `load_lora`) applied to `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`. `lora_down` (`A`) uses Kaiming init; `lora_up` (`B`) uses zero init. |
| `head.py` | `JointSchemaHead` using `GatedMultiHeadSDPA` (`F.scaled_dot_product_attention` + query-dependent sigmoid output gate) and `SwiGLUFFN` across Stage 1 (evidence routing), Stage 2 (cross-field reasoning), and Stage 3 (lexical prior + gated joint scorer). Includes `decision_distill_loss` (soft CE + soft Brier in `float32`) and `logits_to_predictions`. |
| `train.py` | Pure `bfloat16` training loop (no `GradScaler`) with activation checkpointing, native SDPA on the backbone (`use_kernels=False` for Windows compatibility), and **LoRA+** differential learning rates (`lora_a_lr < lora_b_lr`, separate `head_lr`). |

## Environment & Commands

Python environment: `.venv\Scripts\python.exe` (Windows PowerShell, Python 3.12, CUDA PyTorch).

```powershell
# 1. Prepare headless SmolLM2-135M backbone (run once; excluded from git)
.\.venv\Scripts\python.exe prepare_backbone.py

# 2. Train on SargeDev/jev-distill-corpus-v3 (edit hyperparameters in config.py)
.\.venv\Scripts\python.exe train.py
```

## Coding Conventions

- Keep modules small, modular, and readable—prefer clear descriptive variable names over abbreviations.
- Configuration lives in `config.py` dataclasses (no `argparse` CLI flags).
- Always right-pad sequences in `collate_records` so `(start, end)` token span bookmarks remain valid.
- Always pass `use_cache=False` and `use_kernels=False` when loading/running the backbone on Windows.
- Never commit `smollm2-135m-instruct-backbone/`, `checkpoints/`, `.venv/`, or `.safetensors` weights.
