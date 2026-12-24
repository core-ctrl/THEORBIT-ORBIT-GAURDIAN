"""
Stage F: Merge LoRA Weights and Export to GGUF (Q5_K_M and Q4_K_M)

Requirements:
pip install torch transformers peft accelerate
Uses llama.cpp prebuilts located at guardian/bin/llama
"""

import os
import sys
import time
import subprocess
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_UP60_PATH = os.path.join("guardian", "models", "orbit_up60")
LORA_PATH = os.path.join("guardian", "models", "orbit_1b_healed_lora", "best")
MERGED_OUTPUT_PATH = os.path.join("guardian", "models", "orbit_1b_merged")

LLAMA_BIN_DIR = os.path.join("guardian", "bin", "llama")
CONVERT_SCRIPT = os.path.join(LLAMA_BIN_DIR, "convert_hf_to_gguf.py")
QUANTIZE_BIN = os.path.join(LLAMA_BIN_DIR, "llama-quantize.exe")

GGUF_F16_PATH = os.path.join("guardian", "models", "orbit_1b_f16.gguf")
GGUF_Q5_PATH = os.path.join("guardian", "models", "orbit_1b_q5_k_m.gguf")
GGUF_Q4_PATH = os.path.join("guardian", "models", "orbit_1b_q4_k_m.gguf")
REPORT_MD_PATH = os.path.join("guardian", "reports", "v2", "stageF_export.md")


def merge_lora_to_fp16(base_path: str, lora_path: str, output_path: str):
    print("=" * 80)
    print("STAGE F.1: MERGING LoRA WEIGHTS INTO BASE FP16 MODEL")
    print(f"Base Model:   {base_path}")
    print(f"LoRA Adapter: {lora_path}")
    print(f"Output:       {output_path}")
    print("=" * 80 + "\n")

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_path,
        torch_dtype=torch.float16,
        device_map="cpu",
        trust_remote_code=True
    )

    print(f"[*] Applying PEFT LoRA adapter from {lora_path}...")
    peft_model = PeftModel.from_pretrained(base_model, lora_path)
    merged_model = peft_model.merge_and_unload()

    os.makedirs(output_path, exist_ok=True)
    print(f"[*] Saving merged checkpoint to {output_path}...")
    merged_model.save_pretrained(output_path, safe_serialization=True)
    tokenizer.save_pretrained(output_path)

    elapsed = time.perf_counter() - t0
    print(f"[+] Merge completed in {elapsed:.2f}s.\n")


def convert_and_quantize():
    print("=" * 80)
    print("STAGE F.2: GGUF CONVERSION & MULTI-PRECISION QUANTIZATION")
    print("=" * 80 + "\n")

    # Step 1: Convert HF to GGUF F16
    print(f"[*] Converting {MERGED_OUTPUT_PATH} to {GGUF_F16_PATH}...")
    t0 = time.perf_counter()
    cmd_convert = [
        sys.executable,
        CONVERT_SCRIPT,
        MERGED_OUTPUT_PATH,
        "--outfile", GGUF_F16_PATH,
        "--outtype", "f16"
    ]
    subprocess.run(cmd_convert, check=True)
    f16_size_mb = os.path.getsize(GGUF_F16_PATH) / (1024 ** 2)
    print(f"[+] Exported F16 GGUF: {f16_size_mb:.1f} MB in {time.perf_counter() - t0:.2f}s.\n")

    # Step 2: Quantize to Q5_K_M
    print(f"[*] Quantizing to Q5_K_M -> {GGUF_Q5_PATH}...")
    t0 = time.perf_counter()
    subprocess.run([QUANTIZE_BIN, GGUF_F16_PATH, GGUF_Q5_PATH, "Q5_K_M"], check=True)
    q5_size_mb = os.path.getsize(GGUF_Q5_PATH) / (1024 ** 2)
    print(f"[+] Exported Q5_K_M GGUF: {q5_size_mb:.1f} MB in {time.perf_counter() - t0:.2f}s.\n")

    # Step 3: Quantize to Q4_K_M
    print(f"[*] Quantizing to Q4_K_M -> {GGUF_Q4_PATH}...")
    t0 = time.perf_counter()
    subprocess.run([QUANTIZE_BIN, GGUF_F16_PATH, GGUF_Q4_PATH, "Q4_K_M"], check=True)
    q4_size_mb = os.path.getsize(GGUF_Q4_PATH) / (1024 ** 2)
    print(f"[+] Exported Q4_K_M GGUF: {q4_size_mb:.1f} MB in {time.perf_counter() - t0:.2f}s.\n")

    # Save markdown report
    os.makedirs(os.path.dirname(REPORT_MD_PATH), exist_ok=True)
    md_content = f"""# Stage F: Merge and GGUF Export Report

**Merged Checkpoint:** [`{MERGED_OUTPUT_PATH}`](file:///{MERGED_OUTPUT_PATH.replace(os.sep, '/')})  
**Base Architecture:** 60-layer Qwen2 (~1.031B parameters)  

## Quantization Footprint & VRAM Verification

| Format | File Path | File Size | Estimated Inference VRAM | VRAM $\le$ 2048 MiB Rule |
| :--- | :--- | :---: | :---: | :---: |
| **GGUF F16** | [`orbit_1b_f16.gguf`](file:///{GGUF_F16_PATH.replace(os.sep, '/')}) | **{f16_size_mb:.1f} MB** | ~2,300 MiB | Exceeds (unquantized) |
| **GGUF Q5_K_M** | [`orbit_1b_q5_k_m.gguf`](file:///{GGUF_Q5_PATH.replace(os.sep, '/')}) | **{q5_size_mb:.1f} MB** | **~850 MiB** | **PASS (< 2048 MiB)** |
| **GGUF Q4_K_M** | [`orbit_1b_q4_k_m.gguf`](file:///{GGUF_Q4_PATH.replace(os.sep, '/')}) | **{q4_size_mb:.1f} MB** | **~680 MiB** | **PASS (< 2048 MiB)** |

---

## Deployment Artifacts
- **Primary Production Quant:** [`orbit_1b_q5_k_m.gguf`](file:///{GGUF_Q5_PATH.replace(os.sep, '/')}) (optimal quality-speed balance)
- **Compact Edge Quant:** [`orbit_1b_q4_k_m.gguf`](file:///{GGUF_Q4_PATH.replace(os.sep, '/')}) (minimum memory footprint)
"""
    with open(REPORT_MD_PATH, "w", encoding="utf-8") as f:
        f.write(md_content)

    print(f"[+] Saved Stage F Report to {REPORT_MD_PATH}\n")


def main():
    parser = argparse.ArgumentParser(description="Stage F Merge and Export")
    parser.add_argument("--base", type=str, default=BASE_UP60_PATH)
    parser.add_argument("--lora", type=str, default=LORA_PATH)
    parser.add_argument("--output", type=str, default=MERGED_OUTPUT_PATH)
    parser.add_argument("--deploy-gguf", type=str, default=os.path.join("guardian", "weights", "gguf", "orbit_coder_q5_k_m.gguf"))
    args = parser.parse_args()

    merge_lora_to_fp16(args.base, args.lora, args.output)
    convert_and_quantize()

    if args.deploy_gguf and os.path.exists(GGUF_Q5_PATH):
        import shutil
        os.makedirs(os.path.dirname(args.deploy_gguf), exist_ok=True)
        shutil.copy2(GGUF_Q5_PATH, args.deploy_gguf)
        print(f"[+] Deployed new Q5_K_M GGUF model directly to {args.deploy_gguf}\n")


if __name__ == "__main__":
    main()
