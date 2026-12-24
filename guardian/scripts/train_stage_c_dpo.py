"""
Orbit Guardian - Phase 3 Stage C: Direct Preference Optimization (DPO, beta=0.1)
Optimized for NVIDIA RTX 2050 (4 GB VRAM).
Uses Peft disable_adapter() context to compute reference log-probs in-place
without loading a second model into memory.

DPO Loss Formulation:
  L_DPO = -E [ log sigmoid( beta * (log pi(yw|x)/pi_ref(yw|x) - log pi(yl|x)/pi_ref(yl|x)) ) ]
"""

import os
import sys
import json
import time
import math
import torch
import torch.nn.functional as F
from typing import Dict, Any, List, Tuple, Optional

sys.path.insert(0, os.getcwd())
sys.stdout.reconfigure(encoding="utf-8")

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, get_cosine_schedule_with_warmup
from peft import PeftModel, prepare_model_for_kbit_training

BASE_MODEL_NAME = os.environ.get("BASE_MODEL_NAME", "Qwen/Qwen2.5-Coder-0.5B-Instruct")
STAGE_A_ADAPTER = os.path.join("guardian", "weights", "stage_a_adapter")
DPO_PAIRS_PATH = os.path.join("guardian", "data", "curriculum", "stage_c_dpo_pairs.jsonl")
DPO_WEIGHTS = os.path.join("guardian", "weights", "stage_c_dpo_adapter")
CHECKPOINTS_DIR = os.path.join("guardian", "checkpoints_dpo")

for d in [DPO_WEIGHTS, CHECKPOINTS_DIR]:
    os.makedirs(d, exist_ok=True)

BETA = 0.1
LR = 5e-6
GRAD_ACCUM = 16
MAX_SEQ_LEN = 768
EPOCHS = 1

def log(msg: str):
    print(msg)
    sys.stdout.flush()

def get_batch_logps(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Compute per-token log-probabilities summed over target tokens."""
    log_probs = F.log_softmax(logits, dim=-1)
    # Shift so that tokens < n predict n
    shift_log_probs = log_probs[:, :-1, :]
    shift_labels = labels[:, 1:]
    
    loss_mask = shift_labels != -100
    shift_labels[shift_labels == -100] = 0
    
    per_token_logps = torch.gather(shift_log_probs, dim=2, index=shift_labels.unsqueeze(2)).squeeze(2)
    return (per_token_logps * loss_mask).sum(dim=-1)

def compute_dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    reference_chosen_logps: torch.Tensor,
    reference_rejected_logps: torch.Tensor,
    beta: float = BETA
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = reference_chosen_logps - reference_rejected_logps
    logits = pi_logratios - ref_logratios
    losses = -F.logsigmoid(beta * logits)
    
    chosen_rewards = beta * (policy_chosen_logps - reference_chosen_logps).detach()
    rejected_rewards = beta * (policy_rejected_logps - reference_rejected_logps).detach()
    return losses.mean(), chosen_rewards.mean(), rejected_rewards.mean()

def run_dpo_training():
    log("=" * 80)
    log("ORBIT GUARDIAN - STAGE C: DIRECT PREFERENCE OPTIMIZATION (DPO, beta=0.1)")
    log("=" * 80)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 4-bit NF4
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    log("[*] Loading base model for DPO...")
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        local_files_only=True
    )
    base = prepare_model_for_kbit_training(base)
    base.gradient_checkpointing_enable()
    base.config.use_cache = False

    adapter_path = STAGE_A_ADAPTER if os.path.exists(STAGE_A_ADAPTER) else os.path.join("guardian", "weights", "adapter")
    log(f"[*] Attaching active LoRA adapter from: {adapter_path}")
    model = PeftModel.from_pretrained(base, adapter_path, is_trainable=True)

    import bitsandbytes as bnb
    optimizer = bnb.optim.PagedAdamW8bit(model.parameters(), lr=LR, weight_decay=0.01)

    # Ingest DPO Pairs
    if not os.path.exists(DPO_PAIRS_PATH):
        log(f"[!] DPO Pairs dataset not found at {DPO_PAIRS_PATH}. Run Stage B pipeline first.")
        return

    pairs = []
    with open(DPO_PAIRS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                pairs.append(json.loads(line.strip()))
    log(f"[+] Loaded {len(pairs)} preference pairs for DPO.")

    total_steps = (len(pairs) // GRAD_ACCUM) * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=10, num_training_steps=max(50, total_steps))

    model.train()
    optimizer.zero_grad()
    step = 0
    accum_loss = 0.0

    for epoch in range(EPOCHS):
        for idx, pair in enumerate(pairs):
            prompt = pair["prompt"]
            yw = pair["chosen"]
            yl = pair["rejected"]

            # Tokenize chosen and rejected
            p_ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True)
            w_ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}, {"role": "assistant", "content": yw}], tokenize=True)
            l_ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}, {"role": "assistant", "content": yl}], tokenize=True)

            w_input = torch.tensor(w_ids[:MAX_SEQ_LEN], device=model.device).unsqueeze(0)
            w_labels = w_input.clone()
            w_labels[:, :len(p_ids)] = -100

            l_input = torch.tensor(l_ids[:MAX_SEQ_LEN], device=model.device).unsqueeze(0)
            l_labels = l_input.clone()
            l_labels[:, :len(p_ids)] = -100

            # 1. Forward with active LoRA policy
            w_out = model(input_ids=w_input)
            l_out = model(input_ids=l_input)
            policy_w_logps = get_batch_logps(w_out.logits, w_labels)
            policy_l_logps = get_batch_logps(l_out.logits, l_labels)

            # 2. Forward with reference policy (adapter disabled in-place)
            with torch.no_grad():
                with model.disable_adapter():
                    ref_w_out = model(input_ids=w_input)
                    ref_l_out = model(input_ids=l_input)
                    ref_w_logps = get_batch_logps(ref_w_out.logits, w_labels)
                    ref_l_logps = get_batch_logps(ref_l_out.logits, l_labels)

            loss, r_w, r_l = compute_dpo_loss(policy_w_logps, policy_l_logps, ref_w_logps, ref_l_logps, beta=BETA)
            scaled_loss = loss / GRAD_ACCUM
            scaled_loss.backward()
            accum_loss += loss.item()

            if (idx + 1) % GRAD_ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1

                log(f"[DPO Step {step:03d}] Loss: {accum_loss/GRAD_ACCUM:.4f} | R_chosen: {r_w.item():.3f} | R_rejected: {r_l.item():.3f}")
                accum_loss = 0.0

    model.save_pretrained(DPO_WEIGHTS)
    tokenizer.save_pretrained(DPO_WEIGHTS)
    log(f"[+] DPO Training Completed. Model adapter saved to: {DPO_WEIGHTS}")

if __name__ == "__main__":
    run_dpo_training()
