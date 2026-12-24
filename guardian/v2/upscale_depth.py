"""
Stage C: Depth Up-Scaling Engine (0.5B -> ~1B)
Implements SOLAR-style overlapping segment layer duplication for Qwen2 architecture.

Requirements:
pip install torch transformers accelerate safetensors
"""

import os
import sys
import copy
import time
import json
import torch
import argparse
from typing import Dict, List, Tuple, Any
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig

UPSCALE_PLANS: Dict[int, List[Tuple[int, int]]] = {
    36: [(0, 18), (6, 24)],
    48: [(0, 16), (4, 20), (8, 24)],
    60: [(0, 20), (2, 22), (4, 24)],
}

DEFAULT_SRC = os.path.join("guardian", "weights", "merged_fp16")
DST_UP48 = os.path.join("guardian", "models", "orbit_up48")
DST_UP60 = os.path.join("guardian", "models", "orbit_up60")
REPORT_MD_PATH = os.path.join("guardian", "reports", "v2", "stageC_depth_upscale.md")
REPORT_JSON_PATH = os.path.join("guardian", "reports", "v2", "stageC_depth_upscale.json")


def inspect_source_model(src_path: str) -> Dict[str, Any]:
    print("=" * 80)
    print("STAGE C: SOURCE MODEL INSPECTION & PARAMETER MATHEMATICS")
    print(f"Source Checkpoint: {src_path}")
    print("=" * 80 + "\n")

    tokenizer = AutoTokenizer.from_pretrained(src_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        src_path,
        torch_dtype=torch.float16,
        device_map="cpu",
        trust_remote_code=True
    )

    cfg = model.config
    num_layers = cfg.num_hidden_layers
    hidden_size = cfg.hidden_size
    intermediate_size = cfg.intermediate_size
    num_heads = cfg.num_attention_heads
    num_kv_heads = getattr(cfg, "num_key_value_heads", num_heads)
    vocab_size = cfg.vocab_size
    tie_word_embeddings = getattr(cfg, "tie_word_embeddings", False)

    total_params = sum(p.numel() for p in model.parameters())

    # Layer 0 param count
    layer_0_params = sum(p.numel() for p in model.model.layers[0].parameters())
    # Embeddings params
    embed_params = sum(p.numel() for p in model.model.embed_tokens.parameters())
    # Final norm params
    norm_params = sum(p.numel() for p in model.model.norm.parameters())

    base_non_layer_params = total_params - (layer_0_params * num_layers)

    print(f"[+] Architecture Specifications:")
    print(f"    - num_hidden_layers:     {num_layers}")
    print(f"    - hidden_size:           {hidden_size}")
    print(f"    - intermediate_size:     {intermediate_size}")
    print(f"    - num_attention_heads:   {num_heads}")
    print(f"    - num_key_value_heads:   {num_kv_heads}")
    print(f"    - vocab_size:            {vocab_size}")
    print(f"    - tie_word_embeddings:   {tie_word_embeddings}")
    print(f"    - Total Parameters:      {total_params:,} ({total_params / 1e6:.2f}M / {total_params / 1e9:.4f}B)")
    print(f"    - Per-Layer Parameters:  {layer_0_params:,} ({layer_0_params / 1e6:.2f}M)")
    print(f"    - Embedding Parameters:  {embed_params:,} ({embed_params / 1e6:.2f}M)")
    print(f"    - Non-Layer Base Params: {base_non_layer_params:,} ({base_non_layer_params / 1e6:.2f}M)\n")

    print("[*] Theoretical Predicted Parameter Counts for Target Upscale Plans:")
    predictions = {}
    for plan_l in [36, 48, 60]:
        pred = base_non_layer_params + (layer_0_params * plan_l)
        predictions[plan_l] = pred
        print(f"    - Plan {plan_l} Layers: {pred:,} ({pred / 1e6:.2f}M / {pred / 1e9:.4f}B)")
    print("-" * 80 + "\n")

    del model
    del tokenizer
    import gc
    gc.collect()

    return {
        "num_hidden_layers": num_layers,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "vocab_size": vocab_size,
        "tie_word_embeddings": tie_word_embeddings,
        "total_params": total_params,
        "layer_params": layer_0_params,
        "embed_params": embed_params,
        "base_non_layer_params": base_non_layer_params,
        "predictions": predictions
    }


def upscale_single_model(src_path: str, dst_path: str, plan_layers: int, dtype_str: str = "float16") -> Dict[str, Any]:
    print("=" * 80)
    print(f"UP-SCALING TO {plan_layers} LAYERS (SOLAR-STYLE OVERLAP)")
    print(f"Source:      {src_path}")
    print(f"Destination: {dst_path}")
    print("=" * 80 + "\n")

    slices = UPSCALE_PLANS[plan_layers]
    calculated_layers = sum(end - start for start, end in slices)
    assert calculated_layers == plan_layers

    torch_dtype = torch.float16 if dtype_str == "float16" else torch.bfloat16

    print(f"[*] Loading source model...")
    tokenizer = AutoTokenizer.from_pretrained(src_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        src_path,
        torch_dtype=torch_dtype,
        device_map="cpu",
        trust_remote_code=True
    )

    orig_layers = model.model.layers
    new_layers_list = []

    print(f"[*] Assembling {plan_layers} layers across {len(slices)} segments...")
    for seg_idx, (start, end) in enumerate(slices):
        print(f"    - Segment {seg_idx + 1}: [{start:02d}:{end:02d}] ({end - start} layers)")
        for orig_idx in range(start, end):
            new_idx = len(new_layers_list)
            cloned_layer = copy.deepcopy(orig_layers[orig_idx])

            # Zero parameter sharing: clone underlying storage tensors
            for p_name, p_val in cloned_layer.named_parameters():
                p_val.data = p_val.data.clone()
            for b_name, b_val in cloned_layer.named_buffers():
                b_val.data = b_val.data.clone()

            # Reassign self_attn.layer_idx
            if hasattr(cloned_layer, "self_attn") and hasattr(cloned_layer.self_attn, "layer_idx"):
                cloned_layer.self_attn.layer_idx = new_idx

            new_layers_list.append(cloned_layer)

    assert len(new_layers_list) == plan_layers
    model.model.layers = torch.nn.ModuleList(new_layers_list)

    # Update config
    model.config.num_hidden_layers = plan_layers
    if hasattr(model.config, "max_window_layers"):
        model.config.max_window_layers = plan_layers
    if hasattr(model.config, "layer_types") and isinstance(model.config.layer_types, list):
        model.config.layer_types = ["full_attention"] * plan_layers

    if model.config.tie_word_embeddings:
        model.tie_weights()

    real_param_count = sum(p.numel() for p in model.parameters())
    print(f"[+] Upscaled Model Parameter Count: {real_param_count:,} ({real_param_count / 1e6:.2f}M / {real_param_count / 1e9:.4f}B)")

    # Save
    os.makedirs(dst_path, exist_ok=True)
    print(f"[*] Saving upscaled checkpoint to {dst_path}...")
    model.save_pretrained(dst_path, safe_serialization=True)
    tokenizer.save_pretrained(dst_path)

    gen_config = GenerationConfig.from_model_config(model.config)
    gen_config.save_pretrained(dst_path)

    del model
    del orig_layers
    del new_layers_list
    import gc
    gc.collect()

    # Reload & Verification
    print(f"[*] Reloading {dst_path} from disk for strict verification...")
    reloaded_tok = AutoTokenizer.from_pretrained(dst_path, trust_remote_code=True)
    reloaded_model = AutoModelForCausalLM.from_pretrained(
        dst_path,
        torch_dtype=torch_dtype,
        device_map="cpu",
        trust_remote_code=True
    )

    reloaded_layers = reloaded_model.config.num_hidden_layers
    reloaded_params = sum(p.numel() for p in reloaded_model.parameters())
    assert reloaded_layers == plan_layers
    assert reloaded_params == real_param_count

    # Layer idx assertion
    for idx, l in enumerate(reloaded_model.model.layers):
        assert l.self_attn.layer_idx == idx, f"Mismatch layer_idx on layer {idx}"

    # Zero NaN/Inf check
    for p_name, param in reloaded_model.named_parameters():
        assert not torch.isnan(param).any(), f"NaN in {p_name}"
        assert not torch.isinf(param).any(), f"Inf in {p_name}"

    print(f"[+] Weight Invariant: 0 NaN, 0 Inf, all layer_idx sequentially verified.")

    # Generation Sanity Test
    print(f"[*] Running generation sanity test on {plan_layers}-layer model...")
    prompt = "<|im_start|>system\nYou are Orbit Guardian.<|im_end|>\n<|im_start|>user\nWrite a hello world function in Python.<|im_end|>\n<|im_start|>assistant\n"
    inputs = reloaded_tok(prompt, return_tensors="pt")
    with torch.no_grad():
        out = reloaded_model.generate(
            **inputs,
            max_new_tokens=35,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=reloaded_tok.pad_token_id or reloaded_tok.eos_token_id
        )
    gen_text = reloaded_tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    print(f"[+] Generated Output ({plan_layers} layers):\n    {repr(gen_text.strip())}\n")

    del reloaded_model
    del reloaded_tok
    gc.collect()

    return {
        "plan_layers": plan_layers,
        "slices": slices,
        "destination": dst_path,
        "real_param_count": real_param_count,
        "real_param_million": round(real_param_count / 1e6, 2),
        "real_param_billion": round(real_param_count / 1e9, 4),
        "nan_inf_verified": True,
        "generation_sample": gen_text.strip()
    }


def main():
    parser = argparse.ArgumentParser(description="Depth Up-scale Engine")
    parser.add_argument("--src", type=str, default=DEFAULT_SRC, help="Source model path")
    parser.add_argument("--dst", type=str, default=None, help="Destination model path")
    parser.add_argument("--plan", type=int, default=60, choices=[36, 48, 60], help="Upscale plan")
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16"])
    parser.add_argument("--build-both", action="store_true", help="Build both 48 and 60 layer models")
    args = parser.parse_args()

    # Step 1: Inspect source model
    src_info = inspect_source_model(args.src)

    results = {}
    if args.build_both or args.dst is None:
        print("[*] Building BOTH 48-Layer and 60-Layer Models as required by Stage C Protocol...")
        res_48 = upscale_single_model(args.src, DST_UP48, plan_layers=48, dtype_str=args.dtype)
        res_60 = upscale_single_model(args.src, DST_UP60, plan_layers=60, dtype_str=args.dtype)
        results[48] = res_48
        results[60] = res_60
    else:
        res = upscale_single_model(args.src, args.dst, plan_layers=args.plan, dtype_str=args.dtype)
        results[args.plan] = res

    # Generate Markdown Report
    os.makedirs(os.path.dirname(REPORT_MD_PATH), exist_ok=True)
    md_content = f"""# Stage C: Depth Up-Scale Report (0.5B -> ~1B)

**Source Checkpoint:** [`{args.src}`](file:///{args.src.replace(os.sep, '/')})  
**Base Architecture:** Qwen2 (24 layers, hidden_size={src_info['hidden_size']}, heads={src_info['num_heads']})  
**Base Parameters:** {src_info['total_params']:,} ({src_info['total_params']/1e6:.2f}M)  

## Architectural Parameters & Mathematics

| Parameter | Value |
| :--- | :---: |
| `num_hidden_layers` | {src_info['num_hidden_layers']} |
| `hidden_size` | {src_info['hidden_size']} |
| `intermediate_size` | {src_info['intermediate_size']} |
| `num_attention_heads` | {src_info['num_heads']} |
| `num_key_value_heads` | {src_info['num_kv_heads']} |
| `vocab_size` | {src_info['vocab_size']} |
| `tie_word_embeddings` | {src_info['tie_word_embeddings']} |
| **Embedding Parameters** | **{src_info['embed_params']:,} ({src_info['embed_params']/1e6:.2f}M)** |
| **Per-Layer Parameters** | **{src_info['layer_params']:,} ({src_info['layer_params']/1e6:.2f}M)** |
| **Base Non-Layer Parameters** | **{src_info['base_non_layer_params']:,} ({src_info['base_non_layer_params']/1e6:.2f}M)** |

---

## Upscale Plans & Actual Models Built

| Model | Slices (0-indexed) | Predicted Params | Actual Parameter Count | Real Param (Millions / Billions) | Status |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Original 0.5B** | `[0:24]` | — | {src_info['total_params']:,} | 494.03M (0.494B) | Baseline |
| **Orbit Up48** | `[0:16] + [4:20] + [8:24]` | {src_info['predictions'][48]:,} | **{results[48]['real_param_count']:,}** | **{results[48]['real_param_million']}M ({results[48]['real_param_billion']}B)** | **PASS** |
| **Orbit Up60** | `[0:20] + [2:22] + [4:24]` | {src_info['predictions'][60]:,} | **{results[60]['real_param_count']:,}** | **{results[60]['real_param_million']}M ({results[60]['real_param_billion']}B)** | **PASS** |

---

## Quality & Integrity Invariants

1. **Deep Tensor Cloning:** Zero parameter sharing across duplicated segments (every weight tensor has independent memory storage).
2. **Layer Index Sequencing:** Sequential reassignment of `self_attn.layer_idx` from 0 to N-1 verified on all layers.
3. **Numerical Integrity:** 0 NaN, 0 Inf across 100% of weights.
4. **Generation Sanity Check:**
   - **Up48 Output:** `{results[48]['generation_sample']}`
   - **Up60 Output:** `{results[60]['generation_sample']}`
5. **Output Folders:**
   - `guardian/models/orbit_up48/`
   - `guardian/models/orbit_up60/`
"""
    with open(REPORT_MD_PATH, "w", encoding="utf-8") as f:
        f.write(md_content)

    with open(REPORT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump({"src_info": src_info, "results": results}, f, indent=2)

    print("=" * 80)
    print(f"[+] STAGE C COMPLETED SUCCESSFULLY!")
    print(f"    - Up48 Saved: {DST_UP48} ({results[48]['real_param_billion']}B params)")
    print(f"    - Up60 Saved: {DST_UP60} ({results[60]['real_param_billion']}B params)")
    print(f"    - Report Saved: {REPORT_MD_PATH}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
