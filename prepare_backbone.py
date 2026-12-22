"""Download HuggingFaceTB/SmolLM2-135M-Instruct without its language modeling head
and save the transformer backbone.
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

    # AutoModel loads LlamaModel through the final RMSNorm and excludes lm_head.
    backbone = AutoModel.from_pretrained(MODEL_ID, dtype="auto")
    backbone.eval()

    # Mark the saved config as a headless backbone with no tied output embeddings.
    backbone.config.architectures = ["LlamaModel"]
    backbone.config.tie_word_embeddings = False

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    backbone.save_pretrained(OUTPUT_DIR, safe_serialization=True)
    tokenizer.save_pretrained(OUTPUT_DIR)

    gen_cfg = OUTPUT_DIR / "generation_config.json"
    if gen_cfg.exists():
        gen_cfg.unlink()

    print(f"Saved headless backbone and tokenizer to: {OUTPUT_DIR}")

    st_files = sorted(OUTPUT_DIR.glob("*.safetensors"))
    assert st_files, "No .safetensors files found in output directory!"

    all_keys: list[str] = []
    for st_file in st_files:
        with safe_open(st_file, framework="pt", device="cpu") as f:
            all_keys.extend(f.keys())

    lm_head_keys = [k for k in all_keys if "lm_head" in k]
    assert not lm_head_keys, f"Unexpected lm_head keys found: {lm_head_keys}"
    assert "embed_tokens.weight" in all_keys, "Missing embed_tokens.weight"
    assert "norm.weight" in all_keys, "Missing final norm.weight"

    saved_cfg = json.loads((OUTPUT_DIR / "config.json").read_text(encoding="utf-8"))
    print(f"Verified {len(all_keys)} tensors; architectures={saved_cfg.get('architectures')}, hidden_size={saved_cfg.get('hidden_size')}, num_hidden_layers={saved_cfg.get('num_hidden_layers')}")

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
        # In LlamaForCausalLM, hidden_states[-1] is the final norm output before lm_head.
        orig_pre_lm_head = orig_out.hidden_states[-1]
        reloaded_hidden = reloaded_out.last_hidden_state

    max_diff = (reloaded_hidden - orig_pre_lm_head).abs().max().item()
    print(f"Output shape: {tuple(reloaded_hidden.shape)}, dtype={reloaded_hidden.dtype}, max_abs_diff={max_diff}")
    assert max_diff == 0.0, f"Hidden state mismatch! max_diff={max_diff}"

    total_params = sum(p.numel() for p in reloaded.parameters())
    print(f"Verified {total_params:,} backbone parameters in {OUTPUT_DIR}.")


if __name__ == "__main__":
    main()
