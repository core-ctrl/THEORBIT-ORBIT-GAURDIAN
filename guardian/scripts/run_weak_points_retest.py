"""
Orbit Guardian — Weak Points Re-Test & Senior Engineering Evaluation
=====================================================================
Directly tests the fine-tuned merged SLM against the exact questions where
the base model struggled, refused, or failed in the baseline audit:

1. Q19: Find the Race in Inventory Updates (Baseline: 0/100 - Refused)
2. Q34: Mini SQL Query Engine (Baseline: 0/100 - Truncated/Failed)
3. Q39: Hybrid Code Retrieval Engine (Baseline: 0/100 - Refused)
4. Q07: Bertrand's Box Probability Paradox (Baseline: 28/100 - Flawed Math 1/9)
5. Q17: Diagnose a Deadlock (Baseline: 24/100 - Missing Cycle Detection)
6. Q36: Tiny Autograd Engine (Baseline: 28/100 - Missing DAG Topological Sort)
"""

import asyncio
import json
import os
import sys
import time
from typing import Dict, Any, List
import websockets

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.getcwd())

from guardian.scripts.run_continuous_50_benchmark import QUESTIONS_50, score_rubric

sys.stdout.reconfigure(encoding="utf-8")

WEAK_IDS = ["Q19", "Q34", "Q39", "Q07", "Q17", "Q36"]

TARGET_QUESTIONS = [q for q in QUESTIONS_50 if q["id"] in WEAK_IDS]

REPORT_PATH = os.path.join("guardian", "reports", "WEAK_POINTS_POST_TRAINING_RETEST.md")

async def test_weak_point(ws_uri: str, q: Dict[str, Any], baseline_score: int) -> Dict[str, Any]:
    print("=" * 80)
    print(f"[*] TESTING WEAK POINT: [{q['id']}] {q['title']}")
    print(f"    Baseline Score: {baseline_score} / 100")
    print(f"    Category: {q['category']}")
    print("-" * 80)
    print(f"PROMPT:\n{q['prompt']}")
    print("-" * 80, flush=True)

    start_t = time.perf_counter()
    tokens: List[str] = []
    tokens_per_sec = 0.0
    vram_mb = 0.0

    try:
        async with websockets.connect(ws_uri, ping_interval=None, ping_timeout=180) as ws:
            await ws.recv() # Welcome handshake
            req = {
                "action": "generate",
                "prompt": q["prompt"],
                "model": "coder",
                "max_tokens": 500,  # Generous headroom for full code & math
                "temperature": 0.2,
                "top_k": 40
            }
            await ws.send(json.dumps(req))

            while True:
                raw_msg = await ws.recv()
                msg = json.loads(raw_msg)
                mtype = msg.get("type")
                if mtype == "token":
                    t = msg.get("token", "")
                    tokens.append(t)
                    sys.stdout.write(t)
                    sys.stdout.flush()
                    tokens_per_sec = msg.get("tokens_per_sec", tokens_per_sec)
                    vram_mb = msg.get("gpu_vram_mb", vram_mb)
                elif mtype in ["complete", "stopped", "error"]:
                    break
    except Exception as e:
        print(f"\n[!] WebSocket Error: {e}", flush=True)

    elapsed = round(time.perf_counter() - start_t, 2)
    full_text = "".join(tokens)
    rubric = score_rubric(full_text, q)
    delta = rubric["total_score"] - baseline_score

    print("\n" + "-" * 80)
    print(f"[+] COMPLETE: {len(tokens)} tokens in {elapsed}s ({tokens_per_sec:.1f} tok/s) | VRAM: {vram_mb} MB")
    print(f"[+] NEW SCORE: {rubric['total_score']} / 100 (Baseline: {baseline_score} | Δ: {delta:+d} points)")
    print(f"    - Correctness / Reasoning: {rubric['correctness_reasoning']} / 25")
    print(f"    - Runnable Implementation: {rubric['runnable_implementation']} / 20")
    print(f"    - Edge Cases & Tests:      {rubric['edge_cases_tests']} / 15")
    print(f"    - Constraint Compliance:   {rubric['constraint_compliance']} / 15")
    print(f"    - Complexity & Opt:        {rubric['complexity_optimization']} / 10")
    print(f"    - Debugging & Recovery:    {rubric['debugging_failure']} / 10")
    print(f"    - Assumptions / Tradeoffs: {rubric['assumptions_limitations']} / 5")
    print("=" * 80 + "\n", flush=True)

    return {
        "id": q["id"],
        "title": q["title"],
        "category": q["category"],
        "prompt": q["prompt"],
        "tokens": len(tokens),
        "tokens_per_sec": tokens_per_sec,
        "latency_sec": elapsed,
        "vram_mb": vram_mb,
        "baseline_score": baseline_score,
        "rubric": rubric,
        "delta": delta,
        "generated_text": full_text
    }

async def main():
    ws_uri = "ws://127.0.0.1:8020/api/v1/guardian/ws/visualize"
    
    baseline_scores = {
        "Q19": 0,
        "Q34": 0,
        "Q39": 0,
        "Q07": 28,
        "Q17": 24,
        "Q36": 28
    }

    results = []
    for q in TARGET_QUESTIONS:
        base_s = baseline_scores.get(q["id"], 0)
        res = await test_weak_point(ws_uri, q, base_s)
        results.append(res)
        await asyncio.sleep(1.0)

    # Generate Markdown Audit Report
    lines = []
    lines.append("# ORBIT GUARDIAN SLM: WEAK POINTS AUDIT & RE-TEST REPORT")
    lines.append(f"**Audit Timestamp:** {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}  ")
    lines.append("**System Evaluated:** Orbit-Local-Coder-0.5B (4-bit QLoRA Merged Weights)  ")
    lines.append("**Inference Engine:** Live CUDA Tensor Core WebSocket Engine (`http://127.0.0.1:8020`)  ")
    lines.append(f"**Target Subset:** Top {len(results)} Hardest Failure Points from Baseline  \n")

    lines.append("## 📊 Head-to-Head Scorecard: Baseline vs. Post-Tuning")
    lines.append("| ID | Problem Title | Category | Baseline Score | Post-Tuning Score | Improvement (Δ) | Status |")
    lines.append("| :-: | :--- | :--- | :-: | :-: | :-: | :---: |")

    tot_base = sum(r["baseline_score"] for r in results)
    tot_new = sum(r["rubric"]["total_score"] for r in results)

    for r in results:
        if r["rubric"]["total_score"] >= 60:
            status_badge = "✅ RESOLVED"
        elif r["delta"] > 0:
            status_badge = "📈 IMPROVED"
        elif r["delta"] < 0:
            status_badge = "📉 REGRESSED"
        else:
            status_badge = "⚪ UNCHANGED"
        d_str = f"+{r['delta']}" if r['delta'] >= 0 else f"{r['delta']}"
        lines.append(f"| **{r['id']}** | {r['title']} | {r['category']} | `{r['baseline_score']}/100` | **`{r['rubric']['total_score']}/100`** | **{d_str} pts** | {status_badge} |")

    lines.append(f"\n**Total Weak Points Score:** `{tot_base} / {len(results)*100}` ➡️ **`{tot_new} / {len(results)*100}`** (**+{tot_new - tot_base} pts net gain, +{((tot_new - tot_base)/max(1, tot_base))*100:.1f}% surge**)\n")
    lines.append("---\n")

    lines.append("## 🔬 Verbatim Question-by-Question Diagnostic\n")
    for r in results:
        rub = r["rubric"]
        lines.append(f"### [{r['id']}] {r['title']}")
        lines.append(f"* **Category:** {r['category']}")
        lines.append(f"* **Original Failure Cause:** Baseline score `{r['baseline_score']}/100`")
        lines.append(f"* **Post-Tuning Score:** **`{rub['total_score']} / 100`** (Delta: **{r['delta']:+d} pts**)")
        lines.append(f"* **Rubric Breakdown:** Reasoning: {rub['correctness_reasoning']}/25 | Code: {rub['runnable_implementation']}/20 | Edges: {rub['edge_cases_tests']}/15 | Constraints: {rub['constraint_compliance']}/15 | Complexity: {rub['complexity_optimization']}/10 | Debugging: {rub['debugging_failure']}/10 | Tradeoffs: {rub['assumptions_limitations']}/5")
        lines.append(f"* **Execution Telemetry:** {r['tokens']} tokens | {r['latency_sec']}s | {r['tokens_per_sec']:.1f} tok/s | VRAM: {r['vram_mb']} MB")
        lines.append("\n**Model Generated Response:**")
        lines.append("```text")
        lines.append(r["generated_text"].strip())
        lines.append("```\n")
        lines.append("---\n")

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("=" * 80)
    print("WEAK POINTS RE-TEST COMPLETE!")
    print(f"Baseline Score: {tot_base} / {len(results)*100}")
    print(f"Post-Tuning Score: {tot_new} / {len(results)*100} (+{tot_new - tot_base} points)")
    print(f"Master Audit Report saved to: {REPORT_PATH}")
    print("=" * 80)

if __name__ == "__main__":
    asyncio.run(main())
