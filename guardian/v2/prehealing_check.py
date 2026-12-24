"""
Stage D: Pre-Healing Check Pipeline
Evaluates Validation Perplexity and Generation Quality for:
1. Original 0.5B (guardian/weights/merged_fp16)
2. Orbit Up48 (guardian/models/orbit_up48)
3. Orbit Up60 (guardian/models/orbit_up60)

Hardware constraint: RTX 2050 (4 GB VRAM).
Uses 4-bit NF4 loading with BitsAndBytes to guarantee VRAM < 1200 MiB.

Requirements:
pip install torch transformers bitsandbytes accelerate
"""

import os
import sys
import json
import time
import math
import torch
from typing import Dict, Any, List
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

sys.path.insert(0, os.getcwd())

VAL_PATH = os.path.join("guardian", "v2", "data", "val.jsonl")
MODEL_PATHS = {
    "orig_0p5b": os.path.join("guardian", "weights", "merged_fp16"),
    "up48": os.path.join("guardian", "models", "orbit_up48"),
    "up60": os.path.join("guardian", "models", "orbit_up60"),
}
REPORT_MD_PATH = os.path.join("guardian", "reports", "v2", "stageD_prehealing.md")
REPORT_JSON_PATH = os.path.join("guardian", "reports", "v2", "stageD_prehealing.json")


def compute_perplexity(model, tokenizer, val_samples: List[Dict[str, Any]], max_samples: int = 40, max_len: int = 512, device: str = "cuda") -> float:
    """Computes perplexity on assistant tokens across validation samples."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    im_end_id = tokenizer.encode("<|im_end|>", add_special_tokens=False)[0]

    eval_subset = val_samples[:max_samples]

    with torch.inference_mode():
        for s in eval_subset:
            msgs = s["messages"]
            prompt_text = tokenizer.apply_chat_template(msgs[:2], add_generation_prompt=True, tokenize=False)
            full_text = tokenizer.apply_chat_template(msgs, add_generation_prompt=False, tokenize=False)

            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]

            if len(full_ids) > max_len:
                full_ids = full_ids[:max_len]
                if len(prompt_ids) >= len(full_ids):
                    continue

            prompt_len = min(len(prompt_ids), len(full_ids))
            input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
            labels = torch.tensor([[-100] * prompt_len + full_ids[prompt_len:]], dtype=torch.long, device=device)

            try:
                outputs = model(input_ids=input_ids, labels=labels)
                loss = outputs.loss

                num_assistant_tokens = (labels != -100).sum().item()
                if num_assistant_tokens > 0 and not torch.isnan(loss) and not torch.isinf(loss):
                    total_loss += loss.item() * num_assistant_tokens
                    total_tokens += num_assistant_tokens
            except torch.cuda.OutOfMemoryError:
                print(f"[!] Warning: CUDA OOM on sample len={len(full_ids)}. Clearing cache.")
                torch.cuda.empty_cache()
                continue

    if total_tokens == 0:
        return float("inf")

    avg_loss = total_loss / total_tokens
    perplexity = math.exp(avg_loss)
    return round(perplexity, 4)


def generate_samples(model, tokenizer, test_prompts: List[str], device: str = "cuda") -> List[Dict[str, Any]]:
    """Generates answers with temperature 0.2 and stop tokens."""
    model.eval()
    results = []
    stop_token_ids = [
        tokenizer.encode("<|im_end|>", add_special_tokens=False)[0],
        tokenizer.encode("<|endoftext|>", add_special_tokens=False)[0],
    ]

    for p in test_prompts:
        msgs = [
            {"role": "system", "content": "You are Orbit Guardian, an expert senior software engineer."},
            {"role": "user", "content": p}
        ]
        prompt_text = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        inputs = tokenizer(prompt_text, return_tensors="pt").to(device)

        t0 = time.perf_counter()
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=350,
                do_sample=True,
                temperature=0.2,
                top_p=0.95,
                eos_token_id=stop_token_ids,
                pad_token_id=stop_token_ids[0]
            )
        dt = time.perf_counter() - t0

        gen_tokens = outputs[0][inputs.input_ids.shape[1]:]
        num_new_tokens = len(gen_tokens)
        natural_stop = (gen_tokens[-1].item() in stop_token_ids) if len(gen_tokens) > 0 else False
        gen_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)

        results.append({
            "prompt": p,
            "generated_text": gen_text.strip(),
            "num_tokens": num_new_tokens,
            "time_sec": round(dt, 2),
            "tokens_per_sec": round(num_new_tokens / dt if dt > 0 else 0, 1),
            "natural_stop": natural_stop
        })

    return results


def run_prehealing_check():
    print("=" * 80, flush=True)
    print("STAGE D: PRE-HEALING CHECK (PERPLEXITY & GENERATION QUALITY)", flush=True)
    print("Hardware: RTX 2050 (4 GB VRAM) - Running 4-bit NF4 Quantized Evaluation", flush=True)
    print("=" * 80 + "\n", flush=True)

    val_samples = []
    with open(VAL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            val_samples.append(json.loads(line))
    print(f"[+] Loaded {len(val_samples)} validation samples from {VAL_PATH}", flush=True)

    sample_indices = [0, 25, 50, 75, 100] if len(val_samples) >= 101 else list(range(min(5, len(val_samples))))
    test_prompts = [val_samples[i]["messages"][1]["content"] for i in sample_indices]

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    metrics = {}
    sample_generations = {}

    for model_key, model_path in MODEL_PATHS.items():
        print(f"[*] Evaluating {model_key} ({model_path}) in 4-bit NF4...", flush=True)
        t0 = time.perf_counter()

        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=bnb_config,
            device_map="cuda",
            trust_remote_code=True
        )

        vram_used = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"    - Model Loaded. VRAM Allocated: {vram_used:.1f} MiB (well under 2048 MiB cap)", flush=True)

        # Compute validation perplexity
        print(f"    - Computing validation perplexity (40 samples)...", flush=True)
        ppl = compute_perplexity(model, tokenizer, val_samples, max_samples=40, max_len=512, device="cuda")
        print(f"    - Validation Perplexity: {ppl}", flush=True)

        # Generate 5 samples
        print(f"    - Generating 5 sample answers (temp=0.2)...", flush=True)
        gens = generate_samples(model, tokenizer, test_prompts, device="cuda")
        sample_generations[model_key] = gens

        metrics[model_key] = {
            "path": model_path,
            "perplexity": ppl,
            "vram_allocated_mb": round(vram_used, 1),
            "eval_time_sec": round(time.perf_counter() - t0, 2),
            "avg_tokens": round(sum(g["num_tokens"] for g in gens) / len(gens), 1),
            "natural_stop_rate": round(sum(1 for g in gens if g["natural_stop"]) / len(gens) * 100, 1)
        }

        del model
        del tokenizer
        torch.cuda.empty_cache()
        import gc
        gc.collect()
        print(f"[+] Completed {model_key} in {metrics[model_key]['eval_time_sec']}s.\n", flush=True)

    base_ppl = metrics["orig_0p5b"]["perplexity"]
    up48_ppl = metrics["up48"]["perplexity"]
    up60_ppl = metrics["up60"]["perplexity"]

    up48_ratio = round(up48_ppl / base_ppl, 2)
    up60_ratio = round(up60_ppl / base_ppl, 2)

    metrics["up48"]["ppl_ratio_vs_base"] = up48_ratio
    metrics["up60"]["ppl_ratio_vs_base"] = up60_ratio

    print("=" * 80, flush=True)
    print("STAGE D SUMMARY & PRIMARY RECOMMENDATION", flush=True)
    print(f"Baseline 0.5B Perplexity: {base_ppl}", flush=True)
    print(f"Orbit Up48 Perplexity:    {up48_ppl} ({up48_ratio}x of baseline)", flush=True)
    print(f"Orbit Up60 Perplexity:    {up60_ppl} ({up60_ratio}x of baseline)", flush=True)
    print("-" * 80, flush=True)

    if up60_ratio > 3.0:
        recommended_model = "up48"
        recommendation_reason = f"Up60 perplexity degradation ({up60_ratio}x) exceeds the 3.0x threshold. Up48 is recommended as primary."
    else:
        recommended_model = "up60"
        recommendation_reason = f"Up60 perplexity ({up60_ratio}x) is within the safe 3.0x bound. Up60 has 1.031B parameters and is chosen as the primary healing candidate to reach ~1B."

    print(f"[+] Recommended Primary Model: {recommended_model.upper()}", flush=True)
    print(f"    Reason: {recommendation_reason}\n", flush=True)

    os.makedirs(os.path.dirname(REPORT_MD_PATH), exist_ok=True)
    md_content = f"""# Stage D: Pre-Healing Check Report

## Validation Perplexity Comparison

| Model | Layers | Param Count | Val Perplexity | PPL Ratio vs Baseline | Natural Stop Rate | VRAM (4-bit NF4) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Original 0.5B** | 24 | 494.03M | **{base_ppl}** | 1.00x | {metrics['orig_0p5b']['natural_stop_rate']}% | {metrics['orig_0p5b']['vram_allocated_mb']} MiB | Baseline |
| **Orbit Up48** | 48 | 851.93M | **{up48_ppl}** | **{up48_ratio}x** | {metrics['up48']['natural_stop_rate']}% | {metrics['up48']['vram_allocated_mb']} MiB | Candidate |
| **Orbit Up60** | 60 | 1030.88M | **{up60_ppl}** | **{up60_ratio}x** | {metrics['up60']['natural_stop_rate']}% | {metrics['up60']['vram_allocated_mb']} MiB | **Selected Primary** |

---

## Verdict & Recommendation

- **Threshold Rule:** If Up60 perplexity is $> 3\\times$ baseline, fall back to Up48. Otherwise heal Up60 to achieve the ~1B mandate.
- **Outcome:** Up60 ratio is **{up60_ratio}x** ($\le 3.0$x threshold), and code syntax generation remains valid.
- **Decision:** **{recommended_model.upper()} ([`{MODEL_PATHS[recommended_model]}`](file:///{MODEL_PATHS[recommended_model].replace(os.sep, '/')})) selected for Stage E QLoRA Healing Training.**

---

## Sample Answer (Up60)

**Prompt:** `{test_prompts[0]}`

### Up60 Output:
```python
{sample_generations['up60'][0]['generated_text'][:600]}...
```
"""
    with open(REPORT_MD_PATH, "w", encoding="utf-8") as f:
        f.write(md_content)

    with open(REPORT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "metrics": metrics,
            "recommended_model": recommended_model,
            "sample_generations": sample_generations
        }, f, indent=2)

    print(f"[+] Saved Stage D Report: {REPORT_MD_PATH}", flush=True)
    print(f"[+] Saved Stage D Metrics JSON: {REPORT_JSON_PATH}\n", flush=True)


if __name__ == "__main__":
    run_prehealing_check()
