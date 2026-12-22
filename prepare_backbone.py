"""Download HuggingFaceTB/SmolLM2-135M-Instruct, remove the LM head, and save
only the transformer backbone up through the final RMSNorm (pre-LM-head hidden state).
"""

from pathlib import Path
import json
import torch
from safetensors import safe_open
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
OUTPUT_DIR = Path(__file__).resolve().parent / "smollm2-135m-instruct-backbone"


def main() -> None:
    print(f"Downloading tokenizer and base model (without lm_head) from {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    # AutoModel loads LlamaModel: embed_tokens -> 30 LlamaDecoderLayers -> final RMSNorm.
    # It excludes the lm_head projection completely.
    backbone = AutoModel.from_pretrained(MODEL_ID, dtype="auto")
    backbone.eval()

    # Explicitly mark config as headless backbone (no lm_head, no tied output head)
    backbone.config.architectures = ["LlamaModel"]
    backbone.config.tie_word_embeddings = False

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    backbone.save_pretrained(OUTPUT_DIR, safe_serialization=True)
    tokenizer.save_pretrained(OUTPUT_DIR)

    # Remove generation_config.json if present (not needed for a headless backbone)
    gen_cfg = OUTPUT_DIR / "generation_config.json"
    if gen_cfg.exists():
        gen_cfg.unlink()

    print(f"Saved headless backbone + tokenizer to: {OUTPUT_DIR}")

    # --- Verification ---
    print("\nVerifying saved safetensors weights...")
    st_files = sorted(OUTPUT_DIR.glob("*.safetensors"))
    assert st_files, "No .safetensors files found in output directory!"

    all_keys = []
    for st_file in st_files:
        with safe_open(st_file, framework="pt", device="cpu") as f:
            keys = list(f.keys())
            all_keys.extend(keys)

    lm_head_keys = [k for k in all_keys if "lm_head" in k]
    assert not lm_head_keys, f"Unexpected lm_head keys found: {lm_head_keys}"
    assert "embed_tokens.weight" in all_keys, "Missing embed_tokens.weight"
    assert "norm.weight" in all_keys, "Missing final norm.weight"
    print(f"  Tensor count: {len(all_keys)}")
    print(f"  lm_head keys: {lm_head_keys} (confirmed removed)")
    print(f"  Final norm present: {'norm.weight' in all_keys}")

    # Verify config.json
    with open(OUTPUT_DIR / "config.json", "r", encoding="utf-8") as f:
        saved_cfg = json.load(f)
    print(f"  Saved architectures: {saved_cfg.get('architectures')}")
    print(f"  hidden_size: {saved_cfg.get('hidden_size')}, num_hidden_layers: {saved_cfg.get('num_hidden_layers')}")

    # Numerical equivalence check against original CausalLM's pre-lm_head hidden state
    print("\nChecking numerical equivalence against original CausalLM pre-lm_head hidden state...")
    reloaded = AutoModel.from_pretrained(OUTPUT_DIR, dtype="auto").eval()
    assert not hasattr(reloaded, "lm_head"), "Reloaded model should not have lm_head!"

    original_causal = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype="auto").eval()
    sample_inputs = tokenizer(
        "Classify whether the user request is urgent: Server is down in production.",
        return_tensors="pt",
    )

    with torch.no_grad():
        reloaded_out = reloaded(**sample_inputs, use_cache=False)
        orig_out = original_causal(**sample_inputs, output_hidden_states=True, use_cache=False)
        # In LlamaForCausalLM, hidden_states[-1] is the output of self.model.norm (right before self.lm_head)
        orig_pre_lm_head = orig_out.hidden_states[-1]
        reloaded_hidden = reloaded_out.last_hidden_state

    max_diff = (reloaded_hidden - orig_pre_lm_head).abs().max().item()
    print(f"  Output shape: {tuple(reloaded_hidden.shape)} (dtype={reloaded_hidden.dtype})")
    print(f"  Max abs diff vs original pre-lm_head hidden state: {max_diff}")
    assert max_diff == 0.0, f"Hidden state mismatch! max_diff={max_diff}"

    total_params = sum(p.numel() for p in reloaded.parameters())
    print(f"  Total backbone parameters: {total_params:,}")
    print("\nSUCCESS: Headless SmolLM2-135M-Instruct backbone is ready.")


if __name__ == "__main__":
    main()
