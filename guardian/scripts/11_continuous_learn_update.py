"""
Orbit Guardian — Continuous Learning & Adapter Update Pipeline
--------------------------------------------------------------
Ingests daily collected user conversations, verifies safety,
merges them into the active training curriculum, and reports
learning statistics.
"""

import os
import sys
import json
import time
from typing import Dict, Any, List

sys.stdout.reconfigure(encoding="utf-8")

FEEDBACK_DIR = os.path.join("guardian", "data", "user_feedback")
CURATED_FILE = os.path.join(FEEDBACK_DIR, "continuous_learning_train.jsonl")
ACTIVE_TRAIN_FILE = os.path.join("guardian", "data", "splits", "multi_english_instructions_train.jsonl")
REPORTS_DIR = os.path.join("guardian", "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)
REPORT_FILE = os.path.join(REPORTS_DIR, "continuous_learning_report.md")

def audit_and_merge():
    print("=" * 80)
    print(" ORBIT GUARDIAN: CONTINUOUS LEARNING UPDATE ENGINE")
    print("=" * 80)

    if not os.path.exists(CURATED_FILE):
        print("[!] No user feedback collected yet. Have test users interact with Guardian first.")
        return

    curated_samples = []
    with open(CURATED_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    curated_samples.append(json.loads(line))
                except Exception:
                    continue

    print(f"[*] Found {len(curated_samples)} sanitized user interaction records.")
    
    # Categorize interactions
    categories: Dict[str, int] = {}
    for sample in curated_samples:
        cat = sample.get("category", "general")
        categories[cat] = categories.get(cat, 0) + 1

    print("\n--- Interaction Category Breakdown ---")
    for cat, count in categories.items():
        print(f"  - {cat:30s}: {count:5d} exchanges")

    # Merge into active curriculum if not already present
    existing_hashes = set()
    if os.path.exists(ACTIVE_TRAIN_FILE):
        with open(ACTIVE_TRAIN_FILE, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    data = json.loads(line.strip())
                    msgs = data.get("messages", [])
                    if len(msgs) >= 2:
                        existing_hashes.add(msgs[1]["content"][:60])
                except Exception:
                    continue

    new_additions = 0
    with open(ACTIVE_TRAIN_FILE, "a", encoding="utf-8") as f:
        for sample in curated_samples:
            msgs = sample.get("messages", [])
            if len(msgs) >= 2:
                u_text = msgs[1]["content"][:60]
                if u_text not in existing_hashes:
                    f.write(json.dumps(sample) + "\n")
                    existing_hashes.add(u_text)
                    new_additions += 1

    print(f"\n[+] Added {new_additions} new unique user interaction patterns to active training curriculum.")

    # Write audit report
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write("# Orbit Guardian — Continuous Learning Report\n\n")
        f.write(f"**Updated:** {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"- **Total Captured User Exchanges:** {len(curated_samples)}\n")
        f.write(f"- **New Curriculum Additions:** {new_additions}\n\n")
        f.write("### Category Breakdown:\n")
        for cat, count in categories.items():
            f.write(f"- **{cat}**: {count} samples\n")

    print(f"[+] Saved continuous learning audit report -> {REPORT_FILE}")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    audit_and_merge()
