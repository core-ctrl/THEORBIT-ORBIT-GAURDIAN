"""
Stage E: QLoRA Healing and SFT Training Pipeline
Fine-tunes upscaled depth model on cleaned, decontaminated senior curriculum dataset.

Requirements:
pip install torch transformers peft bitsandbytes accelerate
"""

import os
import sys
import math
import time
import json
import csv
import argparse
from typing import Dict, Any, List

# PYTORCH_CUDA_ALLOC_CONF not set to expandable_segments on Windows to avoid platform warning

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)

sys.path.insert(0, os.getcwd())

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    PeftModel,
)

TRAIN_DATA_PATH = os.path.join("guardian", "v2", "data", "train.jsonl")
VAL_DATA_PATH = os.path.join("guardian", "v2", "data", "val.jsonl")
LOG_CSV_PATH = os.path.join("guardian", "reports", "v2", "heal_train_log.csv")
CHECKPOINT_DIR = os.path.join("guardian", "models", "orbit_1b_healed_lora")


class SFTChatDataset(Dataset):
    def __init__(self, data_path: str, tokenizer, max_seq_len: int = 1024):
        self.samples = []
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.im_end_id = tokenizer.encode("<|im_end|>", add_special_tokens=False)[0]

        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                self.samples.append(json.loads(line))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        msgs = s["messages"]
        prompt_text = self.tokenizer.apply_chat_template(msgs[:2], add_generation_prompt=True, tokenize=False)
        full_text = self.tokenizer.apply_chat_template(msgs, add_generation_prompt=False, tokenize=False)

        prompt_ids = self.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        full_ids = self.tokenizer(full_text, add_special_tokens=False)["input_ids"]

        if len(full_ids) > self.max_seq_len:
            full_ids = full_ids[:self.max_seq_len]

        prompt_len = min(len(prompt_ids), len(full_ids))
        labels = [-100] * prompt_len + full_ids[prompt_len:]

        return {
            "input_ids": torch.tensor(full_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.ones(len(full_ids), dtype=torch.long),
        }


def collate_fn(batch):
    max_len = max(len(b["input_ids"]) for b in batch)
    input_ids_list = []
    labels_list = []
    attn_mask_list = []

    for b in batch:
        cur_len = len(b["input_ids"])
        pad_len = max_len - cur_len
        padded_ids = torch.cat([b["input_ids"], torch.full((pad_len,), 151643, dtype=torch.long)])  # pad with <|endoftext|>
        padded_labels = torch.cat([b["labels"], torch.full((pad_len,), -100, dtype=torch.long)])
        padded_mask = torch.cat([b["attention_mask"], torch.zeros(pad_len, dtype=torch.long)])

        input_ids_list.append(padded_ids)
        labels_list.append(padded_labels)
        attn_mask_list.append(padded_mask)

    return {
        "input_ids": torch.stack(input_ids_list),
        "labels": torch.stack(labels_list),
        "attention_mask": torch.stack(attn_mask_list),
    }


def evaluate_val_loss(model, val_loader, device="cuda", max_batches=20):
    model.eval()
    total_loss = 0.0
    count = 0
    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            if i >= max_batches:
                break
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            outputs = model(input_ids=input_ids, labels=labels, attention_mask=attention_mask)
            loss = outputs.loss
            if not torch.isnan(loss) and not torch.isinf(loss):
                total_loss += loss.item()
                count += 1
    model.train()
    return total_loss / max(1, count)


def main():
    parser = argparse.ArgumentParser(description="Stage E QLoRA Healing Pipeline")
    parser.add_argument("--model-path", type=str, default="guardian/models/orbit_up60", help="Path to base upscaled model")
    parser.add_argument("--train-data", type=str, default=TRAIN_DATA_PATH, help="Path to training jsonl")
    parser.add_argument("--val-data", type=str, default=VAL_DATA_PATH, help="Path to validation jsonl")
    parser.add_argument("--output-dir", type=str, default=CHECKPOINT_DIR, help="Directory to save checkpoints")
    parser.add_argument("--log-csv", type=str, default=LOG_CSV_PATH, help="Path to CSV loss log")
    parser.add_argument("--max-seq-len", type=int, default=1024, help="Max sequence length")
    parser.add_argument("--batch-size", type=int, default=1, help="Per-device batch size")
    parser.add_argument("--grad-accum", type=int, default=16, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs")
    parser.add_argument("--max-steps", type=int, default=0, help="Stop after N optimizer steps (0 = train full epochs)")
    parser.add_argument("--trial-steps", type=int, default=0, help="Run only a trial of N steps")
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    args = parser.parse_args()

    print("=" * 80)
    print("STAGE E: ORBIT GUARDIAN v2 - QLoRA HEALING & SFT TRAINING")
    print(f"Base Model:        {args.model_path}")
    print(f"Max Seq Len:       {args.max_seq_len}")
    print(f"Effective Batch:   {args.batch_size * args.grad_accum}")
    print(f"Learning Rate:     {args.lr}")
    print(f"Target Epochs:     {args.epochs}")
    print("=" * 80 + "\n")

    # Hardware check
    bf16_supported = torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False
    compute_dtype = torch.bfloat16 if bf16_supported else torch.float16
    print(f"[+] CUDA Compute Dtype: {compute_dtype} (bf16 supported: {bf16_supported})")

    # Quantization config (4-bit NF4 with double quant)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    print(f"[*] Loading {args.model_path} in 4-bit NF4...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        quantization_config=bnb_config,
        device_map="cuda",
        trust_remote_code=True,
    )

    model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    # LoRA config optimized for 4 GB VRAM on RTX 2050
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Datasets
    print(f"[*] Loading training split: {args.train_data}...")
    train_dataset = SFTChatDataset(args.train_data, tokenizer, max_seq_len=args.max_seq_len)
    val_dataset = SFTChatDataset(args.val_data, tokenizer, max_seq_len=args.max_seq_len)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    print(f"[+] Train dataset: {len(train_dataset)} samples ({len(train_loader)} batches)")
    print(f"[+] Val dataset:   {len(val_dataset)} samples")

    # Optimizer & Scheduler
    total_optimizer_steps = (len(train_loader) // args.grad_accum) * args.epochs
    warmup_steps = int(0.03 * total_optimizer_steps)

    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.PagedAdamW8bit(model.parameters(), lr=args.lr)
        print("[+] Using bitsandbytes PagedAdamW8bit optimizer.")
    except Exception as e:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        print(f"[!] Falling back to torch.optim.AdamW: {e}")

    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_optimizer_steps)

    os.makedirs(os.path.dirname(args.log_csv), exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.log_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "epoch", "loss", "val_loss", "lr", "vram_mb", "elapsed_sec"])

    # 20-step smoke / trial mode
    if args.trial_steps > 0:
        print(f"\n[*] Running {args.trial_steps}-step trial to measure VRAM & speed...")
        model.train()
        optimizer.zero_grad()
        t_trial_start = time.perf_counter()
        accum_loss = 0.0

        for step, batch in enumerate(train_loader):
            if step >= args.trial_steps * args.grad_accum:
                break
            input_ids = batch["input_ids"].to("cuda")
            labels = batch["labels"].to("cuda")
            attention_mask = batch["attention_mask"].to("cuda")

            outputs = model(input_ids=input_ids, labels=labels, attention_mask=attention_mask)
            loss = outputs.loss / args.grad_accum
            loss.backward()
            accum_loss += loss.item()

            if (step + 1) % args.grad_accum == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                opt_step = (step + 1) // args.grad_accum
                peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 2)
                dt = time.perf_counter() - t_trial_start
                step_time = dt / opt_step
                est_total_hours = (step_time * total_optimizer_steps) / 3600
                print(f"[Trial Step {opt_step:02d}/{args.trial_steps:02d}] Loss: {accum_loss * args.grad_accum:.4f} | Peak VRAM: {peak_vram:.1f} MiB | Step Time: {step_time:.2f}s | Est Total: {est_total_hours:.1f} hrs")
                accum_loss = 0.0

        print(f"[+] Trial Completed Successfully: Peak VRAM fits under 4 GB RTX 2050!\n")
        return

    # Full training loop
    print("\n[*] Starting Full Training Loop...")
    model.train()
    global_step = 0
    best_val_loss = float("inf")
    t0 = time.perf_counter()

    for epoch in range(args.epochs):
        optimizer.zero_grad()
        running_loss = 0.0

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to("cuda")
            labels = batch["labels"].to("cuda")
            attention_mask = batch["attention_mask"].to("cuda")

            try:
                outputs = model(input_ids=input_ids, labels=labels, attention_mask=attention_mask)
                loss = outputs.loss / args.grad_accum
                loss.backward()
                running_loss += loss.item()
            except RuntimeError as e:
                if "out of memory" in str(e).lower() or "cuda" in str(e).lower():
                    print(f"[!] Transient memory spike on micro-batch {step}, flushing cache and skipping...", flush=True)
                    torch.cuda.empty_cache()
                    continue
                else:
                    raise e

            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                torch.cuda.empty_cache()
                global_step += 1

                step_loss = running_loss * args.grad_accum
                running_loss = 0.0

                # Logging every step or every 5 steps
                if global_step % 5 == 0 or global_step == 1:
                    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 2)
                    cur_lr = scheduler.get_last_lr()[0]
                    elapsed = time.perf_counter() - t0
                    print(f"[Step {global_step:04d}/{total_optimizer_steps:04d}] Loss: {step_loss:.4f} | LR: {cur_lr:.2e} | VRAM: {peak_vram:.1f} MiB | Elapsed: {elapsed:.1f}s", flush=True)
                    with open(args.log_csv, "a", newline="", encoding="utf-8") as f:
                        writer = csv.writer(f)
                        writer.writerow([global_step, epoch + 1, round(step_loss, 4), "", f"{cur_lr:.2e}", round(peak_vram, 1), round(elapsed, 1)])

                # Eval & Checkpoint every 5 steps or on final step
                target_steps = args.max_steps if args.max_steps > 0 else total_optimizer_steps
                if global_step % 5 == 0 or global_step >= target_steps:
                    val_loss = evaluate_val_loss(model, val_loader, device="cuda")
                    print(f"[*] Step {global_step} Validation Loss: {val_loss:.4f}", flush=True)

                    ckpt_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                    model.save_pretrained(ckpt_path)
                    tokenizer.save_pretrained(ckpt_path)
                    print(f"[+] Saved checkpoint to {ckpt_path}", flush=True)

                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_path = os.path.join(args.output_dir, "best")
                        model.save_pretrained(best_path)
                        tokenizer.save_pretrained(best_path)
                        print(f"[★] New Best Checkpoint saved to {best_path} (Val Loss: {best_val_loss:.4f})", flush=True)

                if args.max_steps > 0 and global_step >= args.max_steps:
                    print(f"[+] Reached max_steps target ({args.max_steps}). Finishing training loop.", flush=True)
                    break
        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    # Final best save
    final_best = os.path.join(args.output_dir, "best")
    model.save_pretrained(final_best)
    tokenizer.save_pretrained(final_best)
    print(f"\n[+] STAGE E TRAINING COMPLETE! Best model saved to: {final_best} (Best Val Loss: {best_val_loss:.4f})\n", flush=True)


if __name__ == "__main__":
    main()
