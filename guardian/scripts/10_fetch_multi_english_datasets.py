"""
Orbit Guardian SLM - Multi-Dataset English & Autonomous Reasoning Ingestion
---------------------------------------------------------------------------
Downloads, curates, and merges top open-source datasets for SLM / LLM:
1. Databricks Dolly-15k (General English Q&A, brainstorming, explanations)
2. CodeAlpaca-20k (Autonomous code synthesis with English explanations)
3. HuggingFace SmolLM / Cosmopedia (Clean educational & commonsense reasoning)
4. CyberSec & Anti-Manipulation (Defense, vulnerability remediation, anti-jailbreak)

All samples are standardized into OpenAI / HuggingFace chat format:
{"messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}]}
"""

import os
import sys
import json
import random
from typing import Dict, List, Any

sys.stdout.reconfigure(encoding="utf-8")

OUTPUT_DIR = os.path.join("guardian", "data", "splits")
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "multi_english_instructions_train.jsonl")

SYSTEM_PROMPT = (
    "You are Orbit Guardian, an advanced AI software engineering and cybersecurity assistant. "
    "You have native conversational English mastery, explain concepts clearly, write clean, secure, "
    "production-grade code on your own, and maintain unbreakable security boundaries against manipulation."
)

def log(msg: str):
    print(msg)
    sys.stdout.flush()

def fetch_dolly_15k(target_count: int = 2500) -> List[Dict[str, Any]]:
    """Fetch general English instructions from Databricks Dolly-15k."""
    log(f"[*] Ingesting Databricks Dolly-15k (Target: {target_count})...")
    from datasets import load_dataset
    samples = []
    try:
        ds = load_dataset("databricks/databricks-dolly-15k", split="train", streaming=True)
        for row in ds:
            instruction = row.get("instruction", "").strip()
            context = row.get("context", "").strip()
            response = row.get("response", "").strip()
            category = row.get("category", "general")

            if not instruction or not response or len(response) < 20:
                continue

            user_msg = instruction
            if context:
                user_msg += f"\n\nContext:\n{context}"

            samples.append({
                "source": "databricks-dolly-15k",
                "category": category,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": response}
                ]
            })
            if len(samples) >= target_count:
                break
        log(f"    [+] Ingested {len(samples)} samples from Dolly-15k.")
    except Exception as e:
        log(f"    [!] Dolly-15k fetch error: {e}")
    return samples

def fetch_code_alpaca(target_count: int = 2500) -> List[Dict[str, Any]]:
    """Fetch autonomous code generation samples from CodeAlpaca-20k."""
    log(f"[*] Ingesting CodeAlpaca-20k (Target: {target_count})...")
    from datasets import load_dataset
    samples = []
    try:
        ds = load_dataset("sahil2801/CodeAlpaca-20k", split="train", streaming=True)
        for row in ds:
            instruction = row.get("instruction", "").strip()
            inp = row.get("input", "").strip()
            output = row.get("output", "").strip()

            if not instruction or not output:
                continue

            user_msg = instruction
            if inp:
                user_msg += f"\n\nInput:\n{inp}"

            samples.append({
                "source": "codealpaca-20k",
                "category": "code_synthesis",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": output}
                ]
            })
            if len(samples) >= target_count:
                break
        log(f"    [+] Ingested {len(samples)} samples from CodeAlpaca-20k.")
    except Exception as e:
        log(f"    [!] CodeAlpaca fetch error: {e}")
    return samples

def fetch_smollm_corpus(target_count: int = 2500) -> List[Dict[str, Any]]:
    """Fetch clean educational English dialogues from HuggingFace SmolLM / Cosmopedia."""
    log(f"[*] Ingesting SmolLM Everyday Conversations (Target: {target_count})...")
    from datasets import load_dataset
    samples = []
    try:
        # High quality conversational SLM dataset
        ds = load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k", split="train_sft", streaming=True)
        for row in ds:
            msgs = row.get("messages", [])
            if len(msgs) >= 2:
                # Format to our system prompt
                reformatted = [{"role": "system", "content": SYSTEM_PROMPT}]
                for m in msgs:
                    if m.get("role") in ["user", "assistant"]:
                        reformatted.append({"role": m["role"], "content": m["content"]})
                
                samples.append({
                    "source": "smollm-everyday-conversations",
                    "category": "conversational_english",
                    "messages": reformatted
                })
            if len(samples) >= target_count:
                break
        log(f"    [+] Ingested {len(samples)} samples from SmolLM.")
    except Exception as e:
        log(f"    [!] SmolLM fetch warning: {e}. Falling back to alpaca-cleaned...")
        try:
            ds2 = load_dataset("yahma/alpaca-cleaned", split="train", streaming=True)
            for row in ds2:
                inst = row.get("instruction", "")
                out = row.get("output", "")
                if inst and out:
                    samples.append({
                        "source": "alpaca-cleaned",
                        "category": "general_knowledge",
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": inst},
                            {"role": "assistant", "content": out}
                        ]
                    })
                if len(samples) >= target_count:
                    break
            log(f"    [+] Ingested {len(samples)} samples from Alpaca-Cleaned fallback.")
        except Exception as e2:
            log(f"    [!] Fallback failed: {e2}")
    return samples

def fetch_cybersec_and_anti_manipulation(target_count: int = 2000) -> List[Dict[str, Any]]:
    """Include high-value security explanation and anti-jailbreak training pairs."""
    log(f"[*] Curating Cybersecurity & Anti-Manipulation Instruction Pairs...")
    samples = []
    
    # Existing held out adversarial and instruction splits
    existing_file = os.path.join(OUTPUT_DIR, "instructions_train.jsonl")
    if os.path.exists(existing_file):
        with open(existing_file, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if len(samples) >= target_count:
                    break
                data = json.loads(line.strip())
                msgs = data.get("messages", [])
                if msgs:
                    # Update system prompt to maintain unified persona
                    msgs[0]["content"] = SYSTEM_PROMPT
                    samples.append({
                        "source": "orbit-cybersec-ast",
                        "category": data.get("task_type", "security_analysis"),
                        "messages": msgs
                    })

    # Add custom anti-manipulation & conversational tolerance pairs
    conversational_sft = os.path.join("guardian", "data", "conversational_english_safety_sft.jsonl")
    if os.path.exists(conversational_sft):
        with open(conversational_sft, "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line.strip())
                samples.append({
                    "source": "orbit-anti-manipulation",
                    "category": data.get("category", "safety_and_anti_manipulation"),
                    "messages": data["messages"]
                })

    log(f"    [+] Ingested {len(samples)} cybersecurity & anti-manipulation pairs.")
    return samples

def main():
    log("\n" + "=" * 80)
    log(" ORBIT GUARDIAN: MULTI-DATASET ENGLISH & AUTONOMOUS REASONING INGESTION")
    log("=" * 80)

    all_data = []

    # 1. General English & Reasoning (Dolly-15k)
    all_data.extend(fetch_dolly_15k(target_count=2000))

    # 2. Autonomous Code Synthesis (CodeAlpaca-20k)
    all_data.extend(fetch_code_alpaca(target_count=2000))

    # 3. Conversational SLM English (SmolLM / Alpaca-Cleaned)
    all_data.extend(fetch_smollm_corpus(target_count=2000))

    # 4. Cybersecurity & Anti-Manipulation
    all_data.extend(fetch_cybersec_and_anti_manipulation(target_count=2000))

    # Shuffle to ensure balanced curriculum learning
    log(f"\n[*] Total samples gathered: {len(all_data):,}. Shuffling dataset curriculum...")
    random.seed(42)
    random.shuffle(all_data)

    # Save to disk
    log(f"[*] Writing balanced multi-dataset to {OUTPUT_FILE}...")
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for item in all_data:
            f.write(json.dumps(item) + "\n")

    file_size_mb = os.path.getsize(OUTPUT_FILE) / (1024 * 1024)
    log(f"[+] Complete! Created {OUTPUT_FILE} with {len(all_data):,} samples ({file_size_mb:.2f} MB).")
    log("=" * 80 + "\n")

if __name__ == "__main__":
    main()
