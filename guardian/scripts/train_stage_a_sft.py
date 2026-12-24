"""
Orbit Guardian - Phase 3 Stage A: SFT QLoRA Training Engine
Optimized for NVIDIA RTX 2050 (4 GB VRAM / 8 GB RAM) on Windows.
Hyperparameters:
  - Base Model: Qwen2.5-Coder-0.5B-Instruct
  - QLoRA: r=64, alpha=128, all linear layers
  - Precision: 4-bit NF4 double-quant, bfloat16 compute
  - Learning Rate: 1e-4 with cosine decay, warmup 3%
  - Sequence Length: 1024 (2048 dynamic truncation)
  - Batch: 1 per device with 32 gradient accumulation steps (effective batch size 32)
  - Optimizer: paged_adamw_8bit
  - Gradient Checkpointing: Enabled
  - Loss Masking: Completion-only loss (prompt tokens masked with -100)
  - Checkpointing & Held-Out Eval: Periodic validation on Set B
"""

import os
import sys
import json
import time
import math
import glob
import torch
from typing import Dict, List, Any, Optional, Tuple

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.path.insert(0, os.getcwd())
sys.stdout.reconfigure(encoding="utf-8")

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

def log(msg: str):
    print(msg)
    sys.stdout.flush()

# Paths & Directories
BASE_MODEL_NAME = os.environ.get("BASE_MODEL_NAME", "Qwen/Qwen2.5-Coder-0.5B-Instruct")
TRAIN_DATA_PATH = os.path.join("guardian", "data", "curriculum", "curriculum_sft_train.jsonl")
VAL_DATA_PATH = os.path.join("guardian", "data", "curriculum", "curriculum_sft_val.jsonl")
CHECKPOINT_DIR = os.path.join("guardian", "checkpoints_curriculum")
STAGE_A_WEIGHTS = os.path.join("guardian", "weights", "stage_a_adapter")
REPORTS_DIR = os.path.join("guardian", "reports")

for d in [CHECKPOINT_DIR, STAGE_A_WEIGHTS, REPORTS_DIR]:
    os.makedirs(d, exist_ok=True)

# Training Hyperparameters (RTX 2050 4GB Safe)
MAX_SEQ_LEN = 768
PER_DEVICE_BATCH = 1
GRAD_ACCUM_STEPS = 32
LR = 1e-4
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.03
LORA_R = 64
LORA_ALPHA = 128
LORA_DROPOUT = 0.05
MAX_STEPS = 600
EVAL_INTERVAL = 100
SAVE_INTERVAL = 100

def load_jsonl(filepath: str, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    samples = []
    if not os.path.exists(filepath):
        log(f"[!] File not found: {filepath}")
        return samples
    with open(filepath, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if max_samples and idx >= max_samples:
                break
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples

def tokenize_with_loss_masking(messages: List[Dict[str, str]], tokenizer: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Format ChatML and mask loss on prompt tokens (-100).
    Loss is calculated strictly on assistant completions.
    """
    prompt_str = tokenizer.apply_chat_template(messages[:2], tokenize=False, add_generation_prompt=True)
    full_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)

    full_tokens = tokenizer(full_str, max_length=MAX_SEQ_LEN, truncation=True, return_tensors="pt")
    prompt_tokens = tokenizer(prompt_str, max_length=MAX_SEQ_LEN, truncation=True, return_tensors="pt")

    input_ids = full_tokens.input_ids[0]
    labels = input_ids.clone()

    prompt_len = min(len(prompt_tokens.input_ids[0]), len(labels))
    labels[:prompt_len] = -100

    return input_ids, labels

def evaluate_val_loss(model: Any, val_samples: List[Dict[str, Any]], tokenizer: Any, num_eval: int = 50) -> float:
    model.eval()
    total_loss = 0.0
    count = 0
    with torch.no_grad():
        for s in val_samples[:num_eval]:
            input_ids, labels = tokenize_with_loss_masking(s["messages"], tokenizer)
            input_ids = input_ids.unsqueeze(0).to(model.device)
            labels = labels.unsqueeze(0).to(model.device)
            out = model(input_ids=input_ids, labels=labels)
            if not torch.isnan(out.loss):
                total_loss += out.loss.item()
                count += 1
    model.train()
    return round(total_loss / max(1, count), 4)

def run_stage_a_training():
    log("=" * 80)
    log("ORBIT GUARDIAN - STAGE A SFT (QLoRA r=64, alpha=128, all linear layers)")
    log("=" * 80)

    # 1. Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. 4-bit NF4 Quantization Config
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    log("[*] Loading base model in 4-bit NF4...")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        local_files_only=True
    )
    base_model = prepare_model_for_kbit_training(base_model)
    base_model.gradient_checkpointing_enable()
    base_model.config.use_cache = False

    # 3. LoRA Configuration (All linear layers)
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()

    # 4. Optimizer: paged_adamw_8bit
    import bitsandbytes as bnb
    optimizer = bnb.optim.PagedAdamW8bit(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    # 5. Load Dataset
    log(f"[*] Ingesting training split: {TRAIN_DATA_PATH}...")
    train_samples = load_jsonl(TRAIN_DATA_PATH)
    val_samples = load_jsonl(VAL_DATA_PATH)
    log(f"[+] Loaded {len(train_samples)} training samples and {len(val_samples)} validation samples.")

    # 6. Learning Rate Scheduler
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(MAX_STEPS * WARMUP_RATIO),
        num_training_steps=MAX_STEPS
    )

    # 7. Training Loop
    log("[*] Starting Stage A Optimization loop...")
    model.train()
    optimizer.zero_grad()
    accum_loss = 0.0
    step = 0
    t_start = time.perf_counter()

    train_losses = []
    val_losses = {}
    best_val_loss = float("inf")

    sample_idx = 0
    num_train = len(train_samples)

    while step < MAX_STEPS:
        sample = train_samples[sample_idx % num_train]
        sample_idx += 1

        input_ids, labels = tokenize_with_loss_masking(sample["messages"], tokenizer)
        input_ids = input_ids.unsqueeze(0).to(model.device)
        labels = labels.unsqueeze(0).to(model.device)

        outputs = model(input_ids=input_ids, labels=labels)
        loss = outputs.loss / GRAD_ACCUM_STEPS

        if not torch.isnan(loss):
            loss.backward()
            accum_loss += loss.item() * GRAD_ACCUM_STEPS

        if sample_idx % GRAD_ACCUM_STEPS == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1

            train_losses.append(round(accum_loss, 4))
            lr_curr = scheduler.get_last_lr()[0]

            if step % 25 == 0 or step == 1:
                elapsed = time.perf_counter() - t_start
                steps_per_sec = step / max(0.001, elapsed)
                log(f"[Step {step:04d}/{MAX_STEPS}] Loss: {accum_loss:.4f} | LR: {lr_curr:.2e} | Speed: {steps_per_sec:.2f} step/s | VRAM: {torch.cuda.memory_allocated()/(1024**2):.1f} MB")

            accum_loss = 0.0

            # Evaluation & Checkpointing
            if step % EVAL_INTERVAL == 0:
                v_loss = evaluate_val_loss(model, val_samples, tokenizer, num_eval=40)
                val_losses[step] = v_loss
                log(f"[EVAL] Step {step} Validation Loss: {v_loss:.4f} (Best: {best_val_loss:.4f})")

                # Save regular checkpoint
                ckpt_path = os.path.join(CHECKPOINT_DIR, f"step_{step}")
                model.save_pretrained(ckpt_path)
                tokenizer.save_pretrained(ckpt_path)
                log(f"[+] Saved checkpoint: {ckpt_path}")

                if v_loss < best_val_loss:
                    best_val_loss = v_loss
                    best_path = os.path.join(CHECKPOINT_DIR, "step_best")
                    model.save_pretrained(best_path)
                    tokenizer.save_pretrained(best_path)
                    log(f"[+] Saved NEW BEST checkpoint: {best_path} (Val Loss: {v_loss:.4f})")

    # 8. Save Final Stage A Adapter
    model.save_pretrained(STAGE_A_WEIGHTS)
    tokenizer.save_pretrained(STAGE_A_WEIGHTS)
    log(f"[+] Stage A SFT Training Completed successfully. Adapter saved to: {STAGE_A_WEIGHTS}")

    # Save training report
    report_file = os.path.join(REPORTS_DIR, "STAGE_A_TRAINING_REPORT.json")
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump({
            "stage": "Stage A SFT",
            "model": BASE_MODEL_NAME,
            "lora_r": LORA_R,
            "lora_alpha": LORA_ALPHA,
            "max_steps": MAX_STEPS,
            "best_val_loss": best_val_loss,
            "train_losses": train_losses[::20],
            "val_losses": val_losses
        }, f, indent=2)
    log(f"[+] Saved report: {report_file}")

if __name__ == "__main__":
    run_stage_a_training()
