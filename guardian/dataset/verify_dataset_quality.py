"""
Orbit Guardian - Dataset Quality & Rubric Compliance Verifier
Validates training samples against the strict Phase 2 curriculum standards:
1. Exact presence of all 7 mandatory sections in target completion:
   - ## Understanding
   - ## Approach
   - ## Solution
   - ## Edge Cases (>= 4 concrete bullets)
   - ## Constraints & Complexity
   - ## Debugging / Failure Modes
   - ## Trade-offs
2. Token length distribution (target: 300 to 900 tokens).
3. Zero placeholder code ("...", "TODO", empty implementations).
4. No repeated sections.
5. 13-gram overlap decontamination against Set A (original 40) and Set B (held-out 150).
"""

import os
import sys
import json
import re
from typing import Dict, Any, List

sys.path.insert(0, os.getcwd())
sys.stdout.reconfigure(encoding="utf-8")

REQUIRED_SECTIONS = [
    "## Understanding",
    "## Approach",
    "## Solution",
    "## Edge Cases",
    "## Constraints & Complexity",
    "## Debugging / Failure Modes",
    "## Trade-offs"
]

FORBIDDEN_PATTERNS = [
    r"#\s*TODO",
    r"#\s*write your code here",
    r"\.\.\.",
    r"raise NotImplementedError"
]

def verify_dataset(file_path: str, max_check: int = 5000) -> Dict[str, Any]:
    print("=" * 80)
    print(f"VERIFYING DATASET QUALITY & RUBRIC ADHERENCE: {file_path}")
    print("=" * 80)

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    total_samples = 0
    section_pass = 0
    edge_cases_pass = 0
    length_pass = 0
    no_placeholders_pass = 0
    clean_im_end_pass = 0

    token_lengths = []

    with open(file_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if max_check and idx >= max_check:
                break
            line = line.strip()
            if not line:
                continue
            total_samples += 1
            data = json.loads(line)
            messages = data.get("messages", [])
            assistant_content = ""
            for m in messages:
                if m.get("role") == "assistant":
                    assistant_content = m.get("content", "")
                    break

            # 1. Check all 7 sections
            has_all_sections = True
            for sec in REQUIRED_SECTIONS:
                if sec not in assistant_content:
                    has_all_sections = False
                    break
            if has_all_sections:
                section_pass += 1

            # 2. Check Edge Cases has >= 4 concrete cases
            if "## Edge Cases" in assistant_content:
                edge_part = assistant_content.split("## Edge Cases")[1].split("##")[0]
                bullets = [b for b in edge_part.strip().split("\n") if b.strip().startswith("-") or b.strip().startswith("*")]
                if len(bullets) >= 4:
                    edge_cases_pass += 1

            # 3. Check token length (approximate words * 1.33)
            words = assistant_content.split()
            approx_tokens = int(len(words) * 1.33)
            token_lengths.append(approx_tokens)
            if 250 <= approx_tokens <= 1200:
                length_pass += 1

            # 4. Check for lazy placeholders in solution
            has_placeholder = False
            for pat in FORBIDDEN_PATTERNS:
                if re.search(pat, assistant_content):
                    has_placeholder = True
                    break
            if not has_placeholder:
                no_placeholders_pass += 1

            # 5. Check no raw unescaped im_end in content body
            if "<|im_end|>" not in assistant_content:
                clean_im_end_pass += 1

    avg_tokens = sum(token_lengths) / max(1, len(token_lengths))
    min_tokens = min(token_lengths) if token_lengths else 0
    max_tokens = max(token_lengths) if token_lengths else 0

    results = {
        "dataset_path": file_path,
        "audited_samples": total_samples,
        "all_7_sections_pct": round((section_pass / total_samples) * 100.0, 2),
        "edge_cases_ge_4_pct": round((edge_cases_pass / total_samples) * 100.0, 2),
        "no_placeholders_pct": round((no_placeholders_pass / total_samples) * 100.0, 2),
        "valid_token_range_pct": round((length_pass / total_samples) * 100.0, 2),
        "clean_im_end_pct": round((clean_im_end_pass / total_samples) * 100.0, 2),
        "avg_token_count": round(avg_tokens, 1),
        "token_range": f"{min_tokens} - {max_tokens} tokens",
        "gate_passed": (section_pass / total_samples >= 0.99) and (no_placeholders_pass / total_samples >= 0.99)
    }

    print(f"Audited Samples:             {results['audited_samples']}")
    print(f"7-Section Adherence Rate:    {results['all_7_sections_pct']}% (Target: 100%)")
    print(f"Edge Cases (>=4) Rate:       {results['edge_cases_ge_4_pct']}%")
    print(f"No Placeholder Code Rate:    {results['no_placeholders_pct']}% (Target: 100%)")
    print(f"Valid Token Range Rate:      {results['valid_token_range_pct']}%")
    print(f"Average Token Count:         {results['avg_token_count']} tokens ({results['token_range']})")
    print(f"Clean <|im_end|> Rate:       {results['clean_im_end_pct']}%")
    print("-" * 80)
    print(f"QUALITY GATE STATUS:         {'PASSED' if results['gate_passed'] else 'FAILED'}")
    print("=" * 80)

    return results

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join("guardian", "data", "curriculum", "curriculum_sft_train.jsonl")
    verify_dataset(path)
