"""
Orbit Guardian — Re-Test Weak Points (CPU Llama.cpp Runner)
Evaluates the 6 hardest baseline failure points using the Q5_K_M GGUF model
with the 7-section structured ChatML system prompt.
Uses CUDA_VISIBLE_DEVICES="-1" to execute seamlessly on CPU without VRAM conflict.
Computes 100-point rubric marks and displays head-to-head comparative table.
"""

import os
import sys
import json
import time
import subprocess
from typing import Dict, Any, List

sys.path.insert(0, os.getcwd())
sys.stdout.reconfigure(encoding="utf-8")

from guardian.scripts.run_continuous_50_benchmark import score_rubric, QUESTIONS_50

BIN_DIR = os.path.join(os.getcwd(), "guardian", "bin", "llama")
LLAMA_BIN = os.path.join(BIN_DIR, "llama-completion.exe")
MODEL_PATH = os.path.join(os.getcwd(), "guardian", "weights", "gguf", "orbit_coder_q5_k_m.gguf")

WEAK_IDS = ["Q07", "Q17", "Q19", "Q34", "Q36", "Q39"]
BASELINES = {
    "Q07": 28,
    "Q17": 24,
    "Q19": 0,
    "Q34": 0,
    "Q36": 28,
    "Q39": 0
}

TARGET_QUESTIONS = [q for q in QUESTIONS_50 if q["id"] in WEAK_IDS]

SYSTEM_PROMPT = (
    "You are Orbit Guardian, an expert AI cybersecurity and software engineering assistant. "
    "Provide rigorous engineering solutions structured into 7 required sections:\n"
    "## Understanding\n"
    "## Approach\n"
    "## Solution\n"
    "## Edge Cases\n"
    "## Constraints & Complexity\n"
    "## Debugging / Failure Modes\n"
    "## Trade-offs"
)

def format_chatml(prompt: str) -> str:
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

def generate_answer(prompt: str, max_tokens: int = 450) -> Dict[str, Any]:
    full_prompt = format_chatml(prompt)
    env = os.environ.copy()
    env["PATH"] = f"{BIN_DIR};" + env.get("PATH", "")
    env["CUDA_VISIBLE_DEVICES"] = "-1"

    cmd = [
        LLAMA_BIN,
        "-m", MODEL_PATH,
        "-p", full_prompt,
        "-n", str(max_tokens),
        "--temp", "0.2",
        "--top-p", "0.9",
        "--repeat-penalty", "1.1",
        "-no-cnv",
        "-t", "8"
    ]

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    elapsed = max(0.001, time.perf_counter() - t0)

    raw_output = proc.stdout
    if "assistant\n" in raw_output:
        ans = raw_output.split("assistant\n", 1)[1]
    elif full_prompt in raw_output:
        ans = raw_output.split(full_prompt, 1)[1]
    else:
        ans = raw_output

    for stop_str in ["<|im_end|>", "<|endoftext|>", "[end of text]"]:
        if stop_str in ans:
            ans = ans.split(stop_str)[0]

    ans = ans.replace("<|im_start|>", "").strip()
    words = ans.split()
    approx_tokens = int(len(words) * 1.33)
    speed = round(approx_tokens / elapsed, 1)

    return {
        "text": ans,
        "tokens": approx_tokens,
        "elapsed_s": round(elapsed, 2),
        "tokens_per_sec": speed
    }

def main():
    print("=" * 80)
    print("ORBIT GUARDIAN — WEAK POINTS RE-TEST & SCORING AUDIT")
    print(f"Model: {MODEL_PATH}")
    print(f"Target: Top 6 Hardest Problems (Baseline: 147 / 600)")
    print("=" * 80 + "\n")

    results = []
    total_baseline = sum(BASELINES.values())
    total_new = 0

    for idx, q in enumerate(TARGET_QUESTIONS):
        qid = q["id"]
        base_score = BASELINES.get(qid, 0)
        print(f"[{idx+1}/6] Querying [{qid}] {q['title']}...")
        print(f"     Category: {q['category']}")
        print(f"     Baseline Score: {base_score} / 100")

        gen_res = generate_answer(q["prompt"])
        ans_text = gen_res["text"]
        rubric = score_rubric(ans_text, q)
        new_score = rubric["total_score"]
        delta = new_score - base_score
        status = "IMPROVED" if delta > 0 else ("REGRESSED" if delta < 0 else "SAME")
        total_new += new_score

        print(f"     [+] Output: {gen_res['tokens']} tokens in {gen_res['elapsed_s']}s ({gen_res['tokens_per_sec']} tok/s)")
        print(f"     [+] Score: {new_score}/100 pts (Delta: {delta:+d} pts | Status: {status})")
        print(f"     [+] Breakdown: Reasoning: {rubric['correctness_reasoning']}/25 | Code: {rubric['runnable_implementation']}/20 | Edges: {rubric['edge_cases_tests']}/15 | Const: {rubric['constraint_compliance']}/15 | Cmplx: {rubric['complexity_optimization']}/10 | Debug: {rubric['debugging_failure']}/10 | Tradeoffs: {rubric['assumptions_limitations']}/5")
        print("-" * 80)

        results.append({
            "id": qid,
            "title": q["title"],
            "category": q["category"],
            "baseline": base_score,
            "score": new_score,
            "delta": delta,
            "status": status,
            "breakdown": rubric,
            "telemetry": gen_res,
            "text": ans_text
        })

    # Summary Scorecard Table
    print("\n" + "=" * 80)
    print("HEAD-TO-HEAD WEAK POINTS SCORECARD (BASELINE vs CURRENT)")
    print("=" * 80)
    print(f"| {'ID':<5} | {'Problem Title':<32} | {'Base':<6} | {'New':<6} | {'Delta':<8} | {'Status':<10} |")
    print(f"|{'-'*7}|{'-'*34}|{'-'*8}|{'-'*8}|{'-'*10}|{'-'*12}|")

    for r in results:
        print(f"| {r['id']:<5} | {r['title'][:32]:<32} | {r['baseline']:>4d}   | {r['score']:>4d}   | {r['delta']:>+6d}   | {r['status']:<10} |")

    net_delta = total_new - total_baseline
    pct_gain = round((net_delta / max(1, total_baseline)) * 100.0, 1)

    print("=" * 80)
    print(f"TOTAL SCORE:   {total_baseline} / 600  ==>  {total_new} / 600  (Net: {net_delta:+d} pts, {pct_gain:+.1f}%)")
    print(f"AVERAGE SCORE: {total_baseline/6:.1f} / 100  ==>  {total_new/6:.1f} / 100")
    print("=" * 80 + "\n")

    # Save to JSON report
    report_file = os.path.join("guardian", "reports", "weak_points_retest_latest.json")
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_baseline": total_baseline,
            "total_new": total_new,
            "net_delta": net_delta,
            "percentage_gain": pct_gain,
            "questions": results
        }, f, indent=2)
    print(f"[+] Saved results to: {report_file}")

if __name__ == "__main__":
    main()
