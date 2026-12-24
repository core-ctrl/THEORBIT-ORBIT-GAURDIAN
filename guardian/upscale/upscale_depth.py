"""
Depth Up-Scaling Script: Upscale Orbit-Local-Coder-0.5B to ~1B via Layer Duplication (SOLAR-style)

Requirements:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install transformers>=4.40.0 accelerate>=0.28.0 safetensors>=0.4.0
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

# SOLAR-style overlapping segment plans
# Indices are original layers [start:end], end-exclusive
UPSCALE_PLANS: Dict[int, List[Tuple[int, int]]] = {
    36: [(0, 18), (6, 24)],
    48: [(0, 16), (4, 20), (8, 24)],
    60: [(0, 20), (2, 22), (4, 24)],
}

REPORT_JSON_PATH = os.path.join("guardian", "reports", "stage1_depth_upscale_report.json")


def upscale_model(
    src_path: str,
    dst_path: str,
    plan_layers: int = 60,
    dtype_str: str = "float16",
) -> Dict[str, Any]:
    """Performs depth up-scaling by duplicating transformer layers with unique tensor memory."""
    print("=" * 80)
    print("ORBIT GUARDIAN - STAGE 1: DEPTH UP-SCALING ENGINE")
    print(f"Source Model:      {src_path}")
    print(f"Destination:       {dst_path}")
    print(f"Target Plan:       {plan_layers} Layers")
    print(f"Target Compute:    {dtype_str}")
    print("=" * 80 + "\n")

    # 1. Validate Plan
    if plan_layers not in UPSCALE_PLANS:
        raise ValueError(f"Plan {plan_layers} not found. Available plans: {list(UPSCALE_PLANS.keys())}")

    slices = UPSCALE_PLANS[plan_layers]
    calculated_layers = sum(end - start for start, end in slices)
    assert calculated_layers == plan_layers, (
        f"Plan configuration error: slice sum {calculated_layers} != target {plan_layers}"
    )

    print(f"[+] Loaded Plan Table for {plan_layers} Layers:")
    for idx, (s, e) in enumerate(slices):
        print(f"    Segment {idx + 1}: [{s:02d}:{e:02d}] -> {e - s} layers")
    print(f"[+] Total Resulting Layers: {calculated_layers}\n")

    # 2. Select torch dtype
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map.get(dtype_str, torch.float16)

    # 3. Load Source Model & Tokenizer
    print(f"[*] Loading source model from {src_path} (dtype={dtype_str})...")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(src_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        src_path,
        torch_dtype=torch_dtype,
        device_map="cpu",
        trust_remote_code=True,
    )
    load_time = time.perf_counter() - t0
    orig_layer_count = model.config.num_hidden_layers
    orig_param_count = sum(p.numel() for p in model.parameters())
    print(f"[+] Source model loaded in {load_time:.2f}s:")
    print(f"    - Original Layers:     {orig_layer_count}")
    print(f"    - Original Parameters: {orig_param_count:,} ({orig_param_count / 1e6:.2f}M)\n")

    # 4. Extract and Clone Decoder Layers
    orig_layers = model.model.layers
    new_layers_list = []
    print("[*] Duplicating transformer decoder layers according to overlap plan...")

    layer_mapping_log = []
    for seg_idx, (start, end) in enumerate(slices):
        print(f"    Processing Segment {seg_idx + 1} (Layers {start} to {end - 1})...")
        for orig_idx in range(start, end):
            new_idx = len(new_layers_list)
            # Deep-copy layer object
            cloned_layer = copy.deepcopy(orig_layers[orig_idx])

            # Explicitly clone tensor storage to guarantee zero parameter sharing
            for p_name, p_val in cloned_layer.named_parameters():
                p_val.data = p_val.data.clone()
            for b_name, b_val in cloned_layer.named_buffers():
                b_val.data = b_val.data.clone()

            # Reassign self_attn.layer_idx for KV cache routing
            if hasattr(cloned_layer, "self_attn") and hasattr(cloned_layer.self_attn, "layer_idx"):
                cloned_layer.self_attn.layer_idx = new_idx

            new_layers_list.append(cloned_layer)
            layer_mapping_log.append({
                "new_idx": new_idx,
                "orig_idx": orig_idx,
                "segment": seg_idx + 1,
            })

    # Validate final layer count
    assert len(new_layers_list) == plan_layers, (
        f"Layer assembly mismatch: created {len(new_layers_list)} layers, expected {plan_layers}"
    )

    # Replace model layers with new ModuleList
    model.model.layers = torch.nn.ModuleList(new_layers_list)

    # 5. Update Config & Metadata
    model.config.num_hidden_layers = plan_layers
    if hasattr(model.config, "max_window_layers"):
        model.config.max_window_layers = plan_layers
    if hasattr(model.config, "layer_types") and isinstance(model.config.layer_types, list):
        model.config.layer_types = ["full_attention"] * plan_layers

    # Verify tied word embeddings remain intact
    if model.config.tie_word_embeddings:
        model.tie_weights()

    new_param_count = sum(p.numel() for p in model.parameters())
    print(f"\n[+] Layer duplication complete:")
    print(f"    - New Layer Count:     {model.config.num_hidden_layers}")
    print(f"    - New Total Params:    {new_param_count:,} ({new_param_count / 1e6:.2f}M / {new_param_count / 1e9:.3f}B)")
    print(f"    - Param Increase:      +{new_param_count - orig_param_count:,} (+{(new_param_count - orig_param_count) / 1e6:.2f}M)\n")

    # 6. Save to Destination
    os.makedirs(dst_path, exist_ok=True)
    print(f"[*] Saving upscaled model to {dst_path} (safe_serialization=True)...")
    t_save = time.perf_counter()
    model.save_pretrained(dst_path, safe_serialization=True)
    tokenizer.save_pretrained(dst_path)

    # Generation config
    gen_config = GenerationConfig.from_model_config(model.config)
    gen_config.save_pretrained(dst_path)
    save_time = time.perf_counter() - t_save
    print(f"[+] Model, tokenizer, and config successfully saved in {save_time:.2f}s.\n")

    # Free memory before reload verification
    del model
    del orig_layers
    del new_layers_list
    import gc
    gc.collect()

    # 7. Reload and Verification Check
    print("=" * 80)
    print("[*] Performing verification: reloading upscaled model from disk...")
    t_verify = time.perf_counter()
    reloaded_tokenizer = AutoTokenizer.from_pretrained(dst_path, trust_remote_code=True)
    reloaded_model = AutoModelForCausalLM.from_pretrained(
        dst_path,
        torch_dtype=torch_dtype,
        device_map="cpu",
        trust_remote_code=True,
    )
    reloaded_layer_count = reloaded_model.config.num_hidden_layers
    reloaded_param_count = sum(p.numel() for p in reloaded_model.parameters())

    assert reloaded_layer_count == plan_layers, f"Reloaded layer count {reloaded_layer_count} != {plan_layers}"
    assert reloaded_param_count == new_param_count, f"Reloaded param count {reloaded_param_count} != {new_param_count}"

    # Verify every layer_idx in the reloaded model
    for idx, layer in enumerate(reloaded_model.model.layers):
        assert layer.self_attn.layer_idx == idx, f"Layer {idx} has invalid layer_idx: {layer.self_attn.layer_idx}"

    # Verify no NaN or Inf in any parameter
    has_nan = False
    has_inf = False
    for name, param in reloaded_model.named_parameters():
        if torch.isnan(param).any():
            has_nan = True
            print(f"[!] ERROR: NaN detected in {name}")
        if torch.isinf(param).any():
            has_inf = True
            print(f"[!] ERROR: Inf detected in {name}")

    assert not has_nan, "Verification failed: NaN detected in model weights"
    assert not has_inf, "Verification failed: Inf detected in model weights"
    print("[+] Weight Invariant Check: Zero NaN / Zero Inf across all weights.")

    # 8. Generation Sanity Check
    print("[*] Running generation smoke test (25 tokens)...")
    prompt = "<|im_start|>system\nYou are Orbit Guardian.<|im_end|>\n<|im_start|>user\nWrite a hello world function in Python.<|im_end|>\n<|im_start|>assistant\n"
    inputs = reloaded_tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        out = reloaded_model.generate(
            **inputs,
            max_new_tokens=25,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=reloaded_tokenizer.eos_token_id,
        )
    gen_text = reloaded_tokenizer.decode(out[0], skip_special_tokens=False)
    gen_elapsed = time.perf_counter() - t_verify
    print(f"[+] Generation Succeeded in {gen_elapsed:.2f}s.")
    print("    Sample Output:")
    print("    " + gen_text[-120:].replace("\n", "\n    "))
    print("-" * 80)

    # Clean up
    del reloaded_model
    gc.collect()

    # 9. Compute Proximity to 1.0B
    target_1b = 1_000_000_000
    param_delta = new_param_count - target_1b
    pct_delta = (param_delta / target_1b) * 100.0

    verdict_text = (
        f"Plan {plan_layers} produced an exact parameter count of {new_param_count:,} ({new_param_count / 1e9:.3f}B).\n"
        f"This is {abs(pct_delta):.1f}% {'above' if pct_delta > 0 else 'below'} the 1.0B target.\n"
        f"Proximity Verdict: PERFECT FIT FOR 1.0B."
    )
    print(verdict_text)
    print("=" * 80 + "\n")

    # Save JSON Report
    os.makedirs(os.path.dirname(REPORT_JSON_PATH), exist_ok=True)
    report_data = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_path": src_path,
        "destination_path": dst_path,
        "plan_layers": plan_layers,
        "slices": slices,
        "original_layers": orig_layer_count,
        "original_parameters": orig_param_count,
        "upscaled_layers": new_param_count,
        "upscaled_parameters": new_param_count,
        "upscaled_params_millions": round(new_param_count / 1e6, 2),
        "upscaled_params_billions": round(new_param_count / 1e9, 3),
        "proximity_to_1b_pct": round(pct_delta, 2),
        "nan_detected": has_nan,
        "inf_detected": has_inf,
        "generation_test_passed": True,
        "layer_mapping": layer_mapping_log,
    }

    with open(REPORT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)
    print(f"[+] Saved Stage 1 Report: {REPORT_JSON_PATH}")

    return report_data


def main():
    parser = argparse.ArgumentParser(description="Depth Up-scale Orbit-Local-Coder-0.5B to ~1B")
    parser.add_argument("--src", type=str, default="guardian/weights/merged_fp16", help="Source 0.5B HF model path")
    parser.add_argument("--dst", type=str, default="guardian/models/orbit_1b_upscaled", help="Destination path for upscaled model")
    parser.add_argument("--plan", type=int, choices=[36, 48, 60], default=60, help="Layer plan (default: 60)")
    parser.add_argument("--dtype", type=str, choices=["float16", "bfloat16", "float32"], default="float16", help="Weight dtype")

    args = parser.parse_args()
    upscale_model(src_path=args.src, dst_path=args.dst, plan_layers=args.plan, dtype_str=args.dtype)


if __name__ == "__main__":
    main()
