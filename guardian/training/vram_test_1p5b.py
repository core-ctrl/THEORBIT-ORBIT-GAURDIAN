"""
VRAM Feasibility Smoke Test: QLoRA Fine-Tuning Qwen2.5-Coder-1.5B on RTX 2050 (4 GB VRAM)

Requirements:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install transformers>=4.40.0 peft>=0.10.0 bitsandbytes>=0.43.0 accelerate>=0.28.0
"""

import os
import sys
import time
import json
import math
import argparse
import subprocess
from typing import Dict, Any, List, Optional

MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
REPORT_JSON_PATH = os.path.join("guardian", "reports", "vram_test_1p5b.json")
REPORT_MD_PATH = os.path.join("guardian", "reports", "vram_test_1p5b.md")


def run_env_checks(verbose: bool = True) -> Dict[str, Any]:
    """Validates the host environment, CUDA, GPU memory, and installed libraries."""
    if verbose:
        print("=" * 80)
        print("ORBIT GUARDIAN - QLoRA 1.5B VRAM FEASIBILITY SMOKE TEST")
        print("=" * 80)

    try:
        import torch
    except ImportError:
        print("[FATAL ERROR] PyTorch is not installed in the active environment.")
        print("Fix: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124")
        sys.exit(1)

    if not torch.cuda.is_available():
        print("[FATAL ERROR] CUDA is not available on this system. An NVIDIA GPU is required.")
        sys.exit(1)

    gpu_name = torch.cuda.get_device_name(0)
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    total_gb = total_bytes / (1024 ** 3)
    free_gb = free_bytes / (1024 ** 3)

    if verbose:
        print(f"[+] GPU Detected:     {gpu_name}")
        print(f"[+] Total VRAM:       {total_gb:.2f} GB ({total_bytes / (1024**2):.1f} MiB)")
        print(f"[+] Free VRAM:        {free_gb:.2f} GB ({free_bytes / (1024**2):.1f} MiB)")
        print(f"[+] PyTorch Version:  {torch.__version__}")
        print(f"[+] CUDA Version:     {torch.version.cuda}")

    # Check transformers
    try:
        import transformers
        if verbose:
            print(f"[+] Transformers:     {transformers.__version__}")
    except ImportError:
        print("[FATAL ERROR] transformers is not installed. Fix: pip install transformers>=4.40.0")
        sys.exit(1)

    # Check peft
    try:
        import peft
        if verbose:
            print(f"[+] PEFT Version:     {peft.__version__}")
    except ImportError:
        print("[FATAL ERROR] peft is not installed. Fix: pip install peft>=0.10.0")
        sys.exit(1)

    # Check bitsandbytes on Windows
    try:
        import bitsandbytes as bnb
        if verbose:
            print(f"[+] BitsAndBytes:     {bnb.__version__}")
        # Validate that CUDA optimizer classes are bound
        _ = bnb.optim.PagedAdamW8bit
    except Exception as e:
        print("\n" + "!" * 80)
        print("[FATAL ERROR] bitsandbytes failed to load or initialize on Windows!")
        print(f"Details: {e}")
        print("FIX:")
        print("  1. Upgrade to official Windows-supported bitsandbytes:")
        print("     pip install --upgrade bitsandbytes>=0.43.0")
        print("  2. Or install the precompiled Windows wheel:")
        print("     pip install https://github.com/jllllll/bitsandbytes-windows-webui/releases/download/wheels/bitsandbytes-0.43.0-py3-none-win_amd64.whl")
        print("!" * 80 + "\n")
        sys.exit(1)

    # Check BF16 support
    bf16_supported = torch.cuda.is_bf16_supported()
    if verbose:
        print(f"[+] BF16 Hardware:    {'Supported' if bf16_supported else 'Not Supported (using float16)'}")

    # VRAM headroom warning if below 3.2 GB
    if free_gb < 3.2:
        if verbose:
            print("\n" + "!" * 80)
            print(f"[WARNING] Free VRAM ({free_gb:.2f} GB) is below 3.2 GB!")
            print("Suggestion: Close GPU-intensive applications (browsers, background inference servers),")
            print("or route your display output to the integrated GPU (Windows graphics settings / MUX switch)")
            print("to avoid unexpected out-of-memory errors during training.")
            print("!" * 80 + "\n")
    elif verbose:
        print(f"[+] VRAM Headroom:    Sufficient ({free_gb:.2f} GB free >= 3.2 GB threshold)")

    if verbose:
        print("=" * 80 + "\n")

    return {
        "gpu_name": gpu_name,
        "total_gb": total_gb,
        "free_gb": free_gb,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "transformers_version": transformers.__version__,
        "peft_version": peft.__version__,
        "bnb_version": bnb.__version__,
        "bf16_supported": bf16_supported,
    }


def generate_synthetic_samples(tokenizer, num_samples: int = 64, target_seq_len: int = 768) -> List[Dict[str, Any]]:
    """
    Generates synthetic samples in chat template matching the strict 7-section senior engineer format.
    Ensures prompt tokens are masked with -100 and assistant tokens (including <|im_end|>) are included in loss.
    """
    topics = [
        ("Bounded Lock-Free Ring Buffer", "atomic compare-and-swap (CAS) pointer progression with power-of-two mask"),
        ("Asynchronous Leaky-Bucket Rate Limiter", "monotonic time delta token leaks with sliding-window microsecond bucketing"),
        ("Distributed Raft Consensus Log", "replicated state machine transitions with term fencing and heartbeats"),
        ("Vector Clock Causal Ordering Engine", "actor-keyed vector clocks with concurrent tie-breaking heuristics"),
        ("Memory-Mapped Append-Only Journal", "virtual memory page commit buffers with CRC32 frame checksumming"),
        ("Zero-Copy IPC Shared Ring Buffer", "POSIX shared memory segments with POSIX futex spin-wait signaling"),
        ("Dynamic Dependency Graph Topological Resolver", "Tarjan strongly-connected component cycle detection with Kahn sort"),
        ("Lossless Byte-Range Sliding Deduplicator", "Rabin-Karp rolling polynomial hashing with content-defined chunking"),
    ]

    im_end_id = tokenizer.encode("<|im_end|>", add_special_tokens=False)[0]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else im_end_id

    dataset = []

    for i in range(num_samples):
        topic_title, topic_mech = topics[i % len(topics)]
        variant = i + 1

        system_msg = {
            "role": "system",
            "content": "You are Orbit Guardian, an expert senior systems and cybersecurity engineer."
        }
        user_msg = {
            "role": "user",
            "content": (
                f"Design and implement a production-grade {topic_title} (Variant {variant}) "
                f"using {topic_mech}. Provide complete runnable implementation, complexity analysis, "
                f"edge cases, and failure recovery."
            )
        }

        # Build technical filler paragraphs to scale the text to target sequence length
        filler_blocks = []
        # Target roughly 4 characters per token
        target_chars = target_seq_len * 4
        while sum(len(b) for b in filler_blocks) < target_chars:
            filler_blocks.append(
                f"    # Invariant check block {len(filler_blocks)+1}: ensure memory fence barrier is enforced.\n"
                f"    # State alignment verification for 64-byte CPU cache-line boundaries.\n"
                f"    # Monotonic epoch counter verification: epoch={variant * 1000 + len(filler_blocks)}.\n"
                f"    assert self.capacity > 0, 'Capacity invariant violated'\n"
            )
        code_filler = "".join(filler_blocks)

        assistant_content = f"""## Understanding
We analyze the architectural requirements for {topic_title} (Scenario #{variant}).
The design demands deterministic bounded latency, zero allocations on the critical path, and resilient error recovery under heavy thread preemption.

## Approach
We apply {topic_mech}. The internal buffers are pre-allocated during initialization. All state transitions use explicit memory order fences to prevent instruction reordering.

## Solution
```python
import sys
import time
import threading
from typing import Optional, List, Dict, Any

class ProductionEngine_{variant}:
    \"\"\"Production-grade {topic_title} with strict bounded resources.\"\"\"
    def __init__(self, capacity: int = 1024):
        self.capacity = capacity
        self.mask = capacity - 1
        self.buffer = [None] * capacity
        self.head = 0
        self.tail = 0
        self.epoch = 0
        self.is_active = True

    def execute_operation(self, payload: Any) -> bool:
        if not self.is_active:
            raise RuntimeError("Engine terminated")
{code_filler}
        return True

    def retrieve_item(self) -> Optional[Any]:
        if not self.is_active or self.head == self.tail:
            return None
        item = self.buffer[self.head]
        self.buffer[self.head] = None
        self.head = (self.head + 1) & self.mask
        return item
```

## Edge Cases
- Full queue saturation triggers non-blocking backpressure notification without dropping valid messages.
- Empty retrieval returns None safely without raising IndexErrors.
- Concurrent shutdown stops ingestion and drains in-flight items safely.
- 64-bit integer wraparound handled via bitwise power-of-two masking.

## Constraints & Complexity
- Time Complexity: O(1) deterministic execution for both push and pop.
- Space Complexity: O(N) bounded pre-allocated memory footprint.
- Memory Limits: Bounded to pre-allocated buffers with zero heap fragmentation.

## Debugging / Failure Modes
- ABA race conditions prevented via monotonic epoch sequencing.
- Thread starvation mitigated by bounded spin-wait yielding to the OS scheduler.
- Corrupted frames caught via runtime CRC32 integrity verification.

## Trade-offs
- Static capacity pre-allocation eliminates GC pauses at the cost of fixed upper bounds.
- Busy-wait spin yielding trades minor CPU cycles for microsecond-level latency responsiveness.
"""

        messages = [system_msg, user_msg, {"role": "assistant", "content": assistant_content}]

        # Apply chat template
        prompt_text = tokenizer.apply_chat_template(messages[:2], add_generation_prompt=True, tokenize=False)
        full_text = tokenizer.apply_chat_template(messages, add_generation_prompt=False, tokenize=False)

        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]

        # Truncate or pad to exactly target_seq_len
        if len(full_ids) >= target_seq_len:
            input_ids = full_ids[:target_seq_len]
            # Ensure the last token is <|im_end|>
            input_ids[-1] = im_end_id
            attention_mask = [1] * target_seq_len
            prompt_len = min(len(prompt_ids), target_seq_len)
            labels = [-100] * prompt_len + input_ids[prompt_len:]
            labels[-1] = im_end_id
        else:
            pad_len = target_seq_len - len(full_ids)
            input_ids = full_ids + [pad_id] * pad_len
            attention_mask = [1] * len(full_ids) + [0] * pad_len
            prompt_len = min(len(prompt_ids), len(full_ids))
            labels = [-100] * prompt_len + full_ids[prompt_len:] + [-100] * pad_len

        # Validation assertions
        assert len(input_ids) == target_seq_len, f"input_ids len {len(input_ids)} != {target_seq_len}"
        assert len(labels) == target_seq_len, f"labels len {len(labels)} != {target_seq_len}"
        assert len(attention_mask) == target_seq_len, f"attention_mask len != {target_seq_len}"
        assert im_end_id in labels, f"<|im_end|> token {im_end_id} must be included in labels!"

        dataset.append({
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        })

    return dataset


def run_single_worker(
    seq_len: int,
    steps: int = 20,
    grad_accum: int = 16,
    lr: float = 2e-4,
    num_samples: int = 64
) -> None:
    """
    Subprocess worker executing exactly one sequence length in an isolated CUDA context.
    Outputs a structured JSON result string upon completion.
    """
    import torch
    from torch.amp import autocast
    import bitsandbytes as bnb
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    result = {
        "seq_len": seq_len,
        "status": "UNKNOWN",
        "peak_allocated_mib": 0.0,
        "peak_reserved_mib": 0.0,
        "avg_sec_per_step": 0.0,
        "tokens_per_sec": 0.0,
        "loss_step_1": None,
        "loss_step_20": None,
        "error": None,
    }

    try:
        # Determine compute dtype (float16 for RTX 2050 compatibility)
        compute_dtype = torch.float16

        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Generate synthetic chat dataset with exact 7 sections
        raw_dataset = generate_synthetic_samples(tokenizer, num_samples=num_samples, target_seq_len=seq_len)

        # 4-bit NF4 Quantization Config
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            quantization_config=bnb_config,
            device_map={"": 0},
            dtype=compute_dtype,
            trust_remote_code=True,
        )

        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

        # LoRA Configuration
        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_config)
        model.train()

        # 8-bit Paged AdamW Optimizer
        optimizer = bnb.optim.PagedAdamW8bit(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr,
        )

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        step_times = []
        loss_step_1 = None
        loss_step_20 = None
        total_tokens_processed = 0

        opt_step = 0
        micro_step = 0
        accum_loss = 0.0
        sample_idx = 0
        t_step_start = time.perf_counter()

        optimizer.zero_grad()

        while opt_step < steps:
            batch = raw_dataset[sample_idx % len(raw_dataset)]
            sample_idx += 1

            input_ids = torch.tensor([batch["input_ids"]], dtype=torch.long, device="cuda")
            attention_mask = torch.tensor([batch["attention_mask"]], dtype=torch.long, device="cuda")
            labels = torch.tensor([batch["labels"]], dtype=torch.long, device="cuda")

            if micro_step == 0:
                t_step_start = time.perf_counter()

            # Forward pass under fp16 autocast
            with autocast(device_type="cuda", dtype=compute_dtype):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                raw_loss = outputs.loss
                scaled_loss = raw_loss / grad_accum

            scaled_loss.backward()
            accum_loss += raw_loss.item()
            micro_step += 1

            # Count active tokens processed
            total_tokens_processed += int(attention_mask.sum().item())

            if micro_step == grad_accum:
                optimizer.step()
                optimizer.zero_grad()
                opt_step += 1
                micro_step = 0

                step_elapsed = time.perf_counter() - t_step_start
                step_times.append(step_elapsed)

                current_avg_loss = accum_loss / grad_accum
                if opt_step == 1:
                    loss_step_1 = round(current_avg_loss, 4)
                if opt_step == steps:
                    loss_step_20 = round(current_avg_loss, 4)

                accum_loss = 0.0

        # Memory telemetry
        peak_alloc = torch.cuda.max_memory_allocated() / (1024 * 1024)
        peak_res = torch.cuda.max_memory_reserved() / (1024 * 1024)
        avg_step_sec = sum(step_times) / max(1, len(step_times))
        total_train_sec = sum(step_times)
        tokens_per_sec = total_tokens_processed / max(0.001, total_train_sec)

        # Check for NaN / Inf
        is_nan = (
            loss_step_1 is None or loss_step_20 is None or
            math.isnan(loss_step_1) or math.isnan(loss_step_20) or
            math.isinf(loss_step_1) or math.isinf(loss_step_20)
        )

        result["status"] = "NaN" if is_nan else "OK"
        result["peak_allocated_mib"] = round(peak_alloc, 1)
        result["peak_reserved_mib"] = round(peak_res, 1)
        result["avg_sec_per_step"] = round(avg_step_sec, 2)
        result["tokens_per_sec"] = round(tokens_per_sec, 1)
        result["loss_step_1"] = loss_step_1
        result["loss_step_20"] = loss_step_20

    except torch.cuda.OutOfMemoryError as oom:
        torch.cuda.empty_cache()
        result["status"] = "OOM"
        result["error"] = "CUDA Out of Memory"
        peak_alloc = torch.cuda.max_memory_allocated() / (1024 * 1024)
        peak_res = torch.cuda.max_memory_reserved() / (1024 * 1024)
        result["peak_allocated_mib"] = round(peak_alloc, 1)
        result["peak_reserved_mib"] = round(peak_res, 1)
    except Exception as ex:
        result["status"] = "ERROR"
        result["error"] = str(ex)

    # Emit JSON result marker for parent orchestrator
    print(f"\n__RESULT_JSON_START__{json.dumps(result)}__RESULT_JSON_END__")


def run_sweep(
    seq_lens: List[int],
    steps: int = 20,
    grad_accum: int = 16,
    lr: float = 2e-4,
    samples: int = 64
) -> None:
    """Orchestrates the sequence length sweep across isolated worker subprocesses."""
    env_info = run_env_checks(verbose=True)

    print("-" * 80)
    print(f"Starting QLoRA Sequence Length Feasibility Sweep: {seq_lens}")
    print(f"Config: Model={MODEL_ID} | LoRA r=16, alpha=32 | Optimizer=PagedAdamW8bit | LR={lr}")
    print(f"Per-run Budget: 20 Optimizer Steps | Batch Size=1 | Grad Accum={grad_accum} (320 forward/backward passes)")
    print("-" * 80 + "\n")

    results = []

    for seq_len in seq_lens:
        print(f"[*] Testing max_seq_len = {seq_len} ... (running isolated 20-step smoke test)")
        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--internal-worker",
            str(seq_len),
            "--steps",
            str(steps),
            "--grad-accum",
            str(grad_accum),
            "--lr",
            str(lr),
            "--samples",
            str(samples),
        ]

        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
        elapsed = time.perf_counter() - t0

        stdout = proc.stdout
        stderr = proc.stderr

        # Parse worker JSON output
        parsed_result = None
        if "__RESULT_JSON_START__" in stdout and "__RESULT_JSON_END__" in stdout:
            try:
                start_marker = "__RESULT_JSON_START__"
                end_marker = "__RESULT_JSON_END__"
                json_str = stdout.split(start_marker)[1].split(end_marker)[0].strip()
                parsed_result = json.loads(json_str)
            except Exception as e:
                parsed_result = {"status": "ERROR", "error": f"JSON parse failure: {e}"}

        if parsed_result is None:
            if "OutOfMemoryError" in stdout or "OutOfMemoryError" in stderr:
                parsed_result = {
                    "seq_len": seq_len,
                    "status": "OOM",
                    "peak_allocated_mib": 0.0,
                    "peak_reserved_mib": 0.0,
                    "avg_sec_per_step": 0.0,
                    "tokens_per_sec": 0.0,
                    "loss_step_1": None,
                    "loss_step_20": None,
                    "error": "CUDA Out of Memory (Worker crash)",
                }
            else:
                parsed_result = {
                    "seq_len": seq_len,
                    "status": "CRASH",
                    "peak_allocated_mib": 0.0,
                    "peak_reserved_mib": 0.0,
                    "avg_sec_per_step": 0.0,
                    "tokens_per_sec": 0.0,
                    "loss_step_1": None,
                    "loss_step_20": None,
                    "error": stderr.strip()[-300:] if stderr else "Non-zero exit code",
                }

        results.append(parsed_result)
        status_flag = parsed_result.get("status", "UNKNOWN")
        alloc = parsed_result.get("peak_allocated_mib", 0.0)
        res = parsed_result.get("peak_reserved_mib", 0.0)
        step_time = parsed_result.get("avg_sec_per_step", 0.0)
        tok_s = parsed_result.get("tokens_per_sec", 0.0)
        l1 = parsed_result.get("loss_step_1")
        l20 = parsed_result.get("loss_step_20")

        print(f"    --> Status: [{status_flag}] | Peak Alloc: {alloc} MiB | Peak Res: {res} MiB | "
              f"Step Time: {step_time}s | Speed: {tok_s} tok/s | Loss: {l1} -> {l20} ({elapsed:.1f}s total)")

    # Print clean summary table
    print("\n" + "=" * 90)
    print("QLoRA 1.5B VRAM FEASIBILITY TEST RESULTS")
    print("=" * 90)
    print(f"{'Max Seq Len':<12} | {'Status':<8} | {'Peak Alloc':<12} | {'Peak Reserved':<14} | {'Step Time':<11} | {'Speed':<11} | {'Loss (1->20)':<16}")
    print("-" * 90)

    for r in results:
        sl = str(r["seq_len"])
        st = r["status"]
        pa = f"{r.get('peak_allocated_mib', 0.0):.1f} MiB"
        pr = f"{r.get('peak_reserved_mib', 0.0):.1f} MiB"
        stt = f"{r.get('avg_sec_per_step', 0.0):.2f}s"
        tps = f"{r.get('tokens_per_sec', 0.0):.1f} t/s"
        l_str = f"{r.get('loss_step_1')} -> {r.get('loss_step_20')}" if r.get('loss_step_1') is not None else "N/A"
        print(f"{sl:<12} | {st:<8} | {pa:<12} | {pr:<14} | {stt:<11} | {tps:<11} | {l_str:<16}")

    print("=" * 90 + "\n")

    # Determine Verdict
    successful_runs = [r for r in results if r["status"] == "OK"]
    if successful_runs:
        best_run = max(successful_runs, key=lambda x: x["seq_len"])
        largest_len = best_run["seq_len"]
        step_sec = best_run["avg_sec_per_step"]
        # 3000 samples at batch_size=1 and grad_accum steps
        # total optimizer steps = 3000 / grad_accum
        total_opt_steps = 3000 / grad_accum
        est_epoch_sec = total_opt_steps * step_sec
        est_hours = int(est_epoch_sec // 3600)
        est_mins = int((est_epoch_sec % 3600) // 60)
        est_secs = int(est_epoch_sec % 60)

        verdict_str = (
            f"VERDICT: SUCCESS! QLoRA 1.5B fits comfortably on your RTX 2050 (4 GB VRAM).\n"
            f"- Largest Valid Sequence Length: {largest_len} tokens\n"
            f"- Peak VRAM at {largest_len} tokens: {best_run['peak_reserved_mib']:.1f} MiB reserved "
            f"({best_run['peak_allocated_mib']:.1f} MiB active)\n"
            f"- Average Optimizer Step Time: {step_sec:.2f}s ({best_run['tokens_per_sec']:.1f} tok/s)\n"
            f"- Estimated Time for 1 Epoch over 3,000 samples: {est_hours}h {est_mins}m {est_secs}s "
            f"({est_epoch_sec:.1f} seconds total)"
        )
    else:
        verdict_str = (
            "VERDICT: FAILED. None of the tested sequence lengths completed with status OK.\n"
            "Recommendations: Reduce LoRA rank (e.g., r=8), decrease batch size, or ensure no other GPU processes are active."
        )

    print(verdict_str)
    print("=" * 90 + "\n")

    # Save Reports
    os.makedirs(os.path.dirname(REPORT_JSON_PATH), exist_ok=True)
    report_data = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_id": MODEL_ID,
        "environment": env_info,
        "results": results,
        "verdict": verdict_str,
    }

    with open(REPORT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)

    # Markdown Report
    md_content = f"""# QLoRA 1.5B VRAM Feasibility Benchmark Report

**Generated:** {time.strftime('%Y-%m-%d %H:%M:%S')}  
**Model:** `{MODEL_ID}` (4-bit NF4, Double Quant)  
**GPU Hardware:** {env_info['gpu_name']} ({env_info['total_gb']:.2f} GB VRAM)  
**Initial Free VRAM:** {env_info['free_gb']:.2f} GB  

## Sequence Length Sweep Results

| Max Seq Len | Status | Peak Allocated | Peak Reserved | Avg Step Time | Speed (tok/s) | Loss (Step 1 -> 20) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for r in results:
        l_str = f"{r.get('loss_step_1')} &rarr; {r.get('loss_step_20')}" if r.get('loss_step_1') is not None else "N/A"
        md_content += (
            f"| **{r['seq_len']}** | `{r['status']}` | {r.get('peak_allocated_mib', 0.0):.1f} MiB | "
            f"{r.get('peak_reserved_mib', 0.0):.1f} MiB | {r.get('avg_sec_per_step', 0.0):.2f}s | "
            f"{r.get('tokens_per_sec', 0.0):.1f} | {l_str} |\n"
        )

    md_content += f"""
---

## Verdict & Epoch Projection

```text
{verdict_str}
```
"""
    with open(REPORT_MD_PATH, "w", encoding="utf-8") as f:
        f.write(md_content)

    print(f"[+] Saved JSON Report: {REPORT_JSON_PATH}")
    print(f"[+] Saved Markdown Report: {REPORT_MD_PATH}")


def main():
    parser = argparse.ArgumentParser(description="VRAM Feasibility Test for QLoRA Qwen2.5-Coder-1.5B")
    parser.add_argument(
        "--seq-lens",
        nargs="+",
        type=int,
        default=[768, 1024, 1536, 2048],
        help="Sequence lengths to sweep (default: 768 1024 1536 2048)",
    )
    parser.add_argument("--steps", type=int, default=20, help="Optimizer steps per test (default: 20)")
    parser.add_argument("--grad-accum", type=int, default=16, help="Gradient accumulation steps (default: 16)")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate (default: 2e-4)")
    parser.add_argument("--samples", type=int, default=64, help="Number of synthetic samples (default: 64)")
    parser.add_argument("--internal-worker", type=int, default=None, help=argparse.SUPPRESS)

    args = parser.parse_args()

    if args.internal_worker is not None:
        run_single_worker(
            seq_len=args.internal_worker,
            steps=args.steps,
            grad_accum=args.grad_accum,
            lr=args.lr,
            num_samples=args.samples,
        )
    else:
        run_sweep(
            seq_lens=args.seq_lens,
            steps=args.steps,
            grad_accum=args.grad_accum,
            lr=args.lr,
            samples=args.samples,
        )


if __name__ == "__main__":
    main()
