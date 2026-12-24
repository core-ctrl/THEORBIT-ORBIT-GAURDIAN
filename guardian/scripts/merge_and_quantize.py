"""
Orbit Guardian - Adapter Merge, GGUF Conversion, and Quantization Pipeline
Merges trained QLoRA adapter into fp16 base model, converts to GGUF,
and produces high-speed Q5_K_M quantized model for the RTX 2050 GPU.
"""

import os
import sys
import json
import time
import subprocess
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.getcwd())
sys.stdout.reconfigure(encoding="utf-8")

BASE_MODEL_NAME = os.environ.get("BASE_MODEL_NAME", "Qwen/Qwen2.5-Coder-0.5B-Instruct")
BIN_DIR = os.path.abspath(os.path.join("guardian", "bin", "llama"))
CONVERT_SCRIPT = os.path.abspath(os.path.join("guardian", "bin", "llama_repo", "convert_hf_to_gguf.py"))
LLAMA_QUANTIZE = os.path.abspath(os.path.join(BIN_DIR, "llama-quantize.exe"))

def merge_adapter(
    adapter_path: str,
    output_dir: str,
    base_model_path: str = BASE_MODEL_NAME
) -> str:
    print(f"[*] Loading base model in float16 from {base_model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        dtype=torch.float16,
        device_map="cpu",
        low_cpu_mem_usage=True
    )

    print(f"[*] Attaching adapter from {adapter_path}...")
    model = PeftModel.from_pretrained(base_model, adapter_path)

    print("[*] Merging LoRA weights into base model...")
    merged_model = model.merge_and_unload()

    print(f"[*] Saving merged float16 model to {output_dir}...")
    os.makedirs(output_dir, exist_ok=True)
    merged_model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)
    print(f"[+] Merged model saved successfully to {output_dir}")

    return output_dir

def convert_to_gguf(merged_dir: str, output_gguf_fp16: str) -> str:
    print(f"[*] Converting {merged_dir} to GGUF float16...")
    os.makedirs(os.path.dirname(output_gguf_fp16), exist_ok=True)
    cmd = [
        sys.executable,
        CONVERT_SCRIPT,
        merged_dir,
        "--outfile", output_gguf_fp16,
        "--outtype", "f16"
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if res.returncode != 0:
        print(f"[-] GGUF conversion error: {res.stderr}")
        raise RuntimeError("GGUF conversion failed.")
    print(f"[+] Converted GGUF saved to {output_gguf_fp16} ({os.path.getsize(output_gguf_fp16)/1024**2:.1f} MB)")
    return output_gguf_fp16

def quantize_gguf(input_gguf: str, output_q5: str, qtype: str = "Q5_K_M") -> str:
    print(f"[*] Quantizing {input_gguf} to {qtype} via llama-quantize...")
    cmd = [LLAMA_QUANTIZE, input_gguf, output_q5, qtype]
    env = os.environ.copy()
    env["PATH"] = f"{BIN_DIR};" + env.get("PATH", "")
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8")
    if res.returncode != 0:
        print(f"[-] Quantization error: {res.stderr}")
        raise RuntimeError("Quantization failed.")
    print(f"[+] Quantized model saved to {output_q5} ({os.path.getsize(output_q5)/1024**2:.1f} MB)")
    return output_q5

def full_pipeline(adapter_dir: str, tag: str = "stage_a"):
    merged_dir = os.path.join("guardian", "weights", f"merged_{tag}")
    gguf_f16 = os.path.join("guardian", "weights", "gguf", f"orbit_coder_{tag}_fp16.gguf")
    gguf_q5 = os.path.join("guardian", "weights", "gguf", f"orbit_coder_{tag}_q5_k_m.gguf")

    merge_adapter(adapter_dir, merged_dir)
    convert_to_gguf(merged_dir, gguf_f16)
    quantize_gguf(gguf_f16, gguf_q5, "Q5_K_M")
    print(f"\n[+] Full pipeline completed! High-speed GGUF ready at: {gguf_q5}")

if __name__ == "__main__":
    adapter = sys.argv[1] if len(sys.argv) > 1 else os.path.join("guardian", "checkpoints_curriculum", "step_best")
    tag = sys.argv[2] if len(sys.argv) > 2 else "stage_a"
    full_pipeline(adapter, tag)
