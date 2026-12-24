"""
Orbit Guardian SLM - Phase 7: LoRA Merge & CPU Export Engine
Merges fine-tuned LoRA adapter weights into base Qwen2.5-Coder-0.5B-Instruct in fp16 precision.
Operates strictly on CPU with low_cpu_mem_usage=True to preserve 8 GB system RAM.
Generates SHA-256 cryptographic hashes for all exported artifacts.
"""

import os
import sys
import json
import time
import hashlib
import torch
from typing import Dict, Any

sys.stdout.reconfigure(encoding="utf-8")

def log(msg: str):
    print(msg)
    sys.stdout.flush()

BASE_MODEL_NAME = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
ADAPTER_DIR = os.path.join("guardian", "weights", "adapter")
MERGED_DIR = os.path.join("guardian", "weights", "merged_fp16")
MANIFEST_PATH = os.path.join("guardian", "weights", "manifest.json")
REPORTS_DIR = os.path.join("guardian", "reports")

for d in [MERGED_DIR, REPORTS_DIR]:
    os.makedirs(d, exist_ok=True)

def calculate_sha256(filepath: str) -> str:
    """Compute SHA-256 checksum of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def merge_and_export():
    log("==========================================================")
    log(" ORBIT GUARDIAN SLM - Phase 7 LoRA Merge & Export (CPU fp16)")
    log("==========================================================")

    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel

    log(f"[*] Loading Tokenizer: {BASE_MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, trust_remote_code=True)

    log("[*] Loading Base Model on CPU in fp16 precision (low_cpu_mem_usage=True)...")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="cpu",
        low_cpu_mem_usage=True,
        trust_remote_code=True
    )

    log(f"[*] Applying LoRA Adapter from {ADAPTER_DIR}...")
    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    
    log("[*] Merging LoRA weights into base model...")
    merged_model = model.merge_and_unload()

    log(f"[*] Saving merged fp16 model to {MERGED_DIR}...")
    merged_model.save_pretrained(MERGED_DIR, max_shard_size="2GB")
    tokenizer.save_pretrained(MERGED_DIR)

    # Calculate SHA-256 Hashes
    log("[*] Computing cryptographic SHA-256 hashes for all merged weights...")
    manifest = {
        "model_name": "Orbit-Guardian-SLM-0.5B",
        "precision": "fp16",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "files": {}
    }

    total_bytes = 0
    for root, _, files in os.walk(MERGED_DIR):
        for f in files:
            full_path = os.path.join(root, f)
            rel_path = os.path.relpath(full_path, MERGED_DIR)
            file_hash = calculate_sha256(full_path)
            f_size = os.path.getsize(full_path)
            total_bytes += f_size
            manifest["files"][rel_path] = {
                "sha256": file_hash,
                "size_bytes": f_size
            }
            log(f"    - {rel_path}: {file_hash[:16]}... ({f_size / 1024**2:.2f} MB)")

    with open(MANIFEST_PATH, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)
    log(f"[+] Signed manifest written -> {MANIFEST_PATH}")
    log(f"[+] Total Merged Model Size: {total_bytes / 1024**2:.2f} MB")

if __name__ == "__main__":
    merge_and_export()
