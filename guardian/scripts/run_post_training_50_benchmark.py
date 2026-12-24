"""
Orbit Guardian — 50-Question Post-Training Benchmark & Comparative Audit
========================================================================
Executes all 50 extreme engineering stress-test problems against the fine-tuned
and merged Orbit Guardian SLM weights via WebSocket.

Compares scores, depth, and reasoning before vs. after fine-tuning.
"""

import asyncio
import json
import os
import sys
import time
from typing import Dict, Any, List
import websockets

from guardian.scripts.run_continuous_50_benchmark import QUESTIONS_50, score_rubric

sys.stdout.reconfigure(encoding="utf-8")

BASELINE_JSON = os.path.join("guardian", "reports", "orbit_slm_50_results.json")
OUTPUT_JSON = os.path.join("guardian", "reports", "orbit_slm_50_post_training_results.json")
OUTPUT_MD = os.path.join("guardian", "reports", "ORBIT_GUARDIAN_50_POST_TRAINING_BENCHMARK.md")

async def run_single_q(ws_uri: str, q: Dict[str, Any], baseline_score: int) -> Dict[str, Any]:
    print(f"\n[*] [{q['id']}/50] {q['title']} (Baseline: {baseline_score}/100)", flush=True)
    start_t = time.perf_counter()
    tokens: List[str] = []
    tokens_per_sec = 0.0
    vram_mb = 0.0

    try:
        async with websockets.connect(ws_uri, ping_interval=None, ping_timeout=180) as ws:
            await ws.recv()  # Initial handshake
            req = {
                "action": "generate",
                "prompt": q["prompt"],
                "model": "coder",
                "max_tokens": 450,  # Elevated from 300 for complete code solutions
                "temperature": 0.2,
                "top_k": 40
            }
            await ws.send(json.dumps(req))

            while True:
                raw_msg = await ws.recv()
                msg = json.loads(raw_msg)
                mtype = msg.get("type")
                if mtype == "token":
                    tokens.append(msg.get("token", ""))
                    tokens_per_sec = msg.get("tokens_per_sec", tokens_per_sec)
                    vram_mb = msg.get("gpu_vram_mb", vram_mb)
                elif mtype in ["complete", "stopped", "error"]:
                    break
    except Exception as e:
        print(f"    [!] Error during WS streaming: {e}", flush=True)

    elapsed = round(time.perf_counter() - start_t, 2)
    full_text = "".join(tokens)
    rubric = score_rubric(full_text, q)
    delta = rubric["total_score"] - baseline_score
    delta_str = f"+{delta}" if delta >= 0 else f"{delta}"

    print(f"    [+] Tokens: {len(tokens)} | Speed: {tokens_per_sec:.1f} tok/s | Score: {rubric['total_score']}/100 (Δ: {delta_str})", flush=True)

    return {
        "id": q["id"],
        "title": q["title"],
        "category": q["category"],
        "tokens_generated": len(tokens),
        "tokens_per_sec": tokens_per_sec,
        "vram_mb": vram_mb,
        "latency_sec": elapsed,
        "baseline_score": baseline_score,
        "rubric": rubric,
        "delta": delta,
        "generated_text": full_text
    }

def generate_markdown_report(all_results: List[Dict[str, Any]]):
    total_new = sum(r["rubric"]["total_score"] for r in all_results)
    total_base = sum(r.get("baseline_score", 0) for r in all_results)
    avg_new = round(total_new / max(1, len(all_results)), 1)
    avg_base = round(total_base / max(1, len(all_results)), 1)
    net_gain = total_new - total_base
    pct_gain = round(((total_new - total_base) / max(1, total_base)) * 100, 1)

    lines = []
    lines.append("# ORBIT GUARDIAN: 50-QUESTION POST-TRAINING BENCHMARK & AUDIT")
    lines.append(f"**Date:** {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}  ")
    lines.append("**Model Architecture:** Qwen2.5-Coder-0.5B-Instruct + 4-bit QLoRA Merged Weights (fp16)  ")
    lines.append("**Weights Location:** `guardian/weights/merged_fp16/model.safetensors`  ")
    lines.append("**Hardware:** NVIDIA GeForce RTX 2050 (4 GB VRAM), Windows 11, CUDA 12.4  \n")

    lines.append("## 🏆 Comparative Executive Summary")
    lines.append("| Metric | Before Fine-Tuning | Post Fine-Tuning | Improvement (Δ) |")
    lines.append("| :--- | :---: | :---: | :---: |")
    lines.append(f"| **Total Score** | `{total_base} / {len(all_results)*100}` | **`{total_new} / {len(all_results)*100}`** | **+{net_gain} pts ({pct_gain:+}%)** |")
    lines.append(f"| **Average Score / Problem** | `{avg_base} / 100` | **`{avg_new} / 100`** | **+{round(avg_new - avg_base, 1)} pts** |")
    lines.append(f"| **Max Sequence Cap** | 300 tokens | 450 tokens | +150 tokens (Full Code) |")
    lines.append(f"| **Questions Evaluated** | {len(all_results)} | {len(all_results)} | 100% |")
    lines.append("\n---\n")

    lines.append("## 📊 Master 50-Question Scorecard & Delta Analysis")
    lines.append("| # | Category | Question Title | Baseline | Post-Tuning | Delta (Δ) | Speed |")
    lines.append("| :-: | :--- | :--- | :-: | :-: | :-: | :-: |")
    for r in all_results:
        d_str = f"🟢 +{r['delta']}" if r['delta'] > 0 else (f"🔴 {r['delta']}" if r['delta'] < 0 else "⚪ 0")
        lines.append(f"| **{r['id']}** | {r['category']} | {r['title']} | {r['baseline_score']} | **{r['rubric']['total_score']}** | {d_str} | {r['tokens_per_sec']:.1f} tok/s |")
    lines.append("\n---\n")

    lines.append("## 🔬 Verbatim Answers & Detailed Rubric Scoring\n")
    for r in all_results:
        rub = r["rubric"]
        lines.append(f"### [{r['id']}] {r['title']}")
        lines.append(f"* **Category:** {r['category']}")
        lines.append(f"* **Score:** **{rub['total_score']} / 100** (Baseline: {r['baseline_score']} | Δ: {r['delta']:+d})")
        lines.append(f"* **Score Breakdown:** Reasoning: {rub['correctness_reasoning']}/25 | Code: {rub['runnable_implementation']}/20 | Edge Cases: {rub['edge_cases_tests']}/15 | Constraints: {rub['constraint_compliance']}/15 | Complexity: {rub['complexity_optimization']}/10 | Debugging: {rub['debugging_failure']}/10 | Assumptions: {rub['assumptions_limitations']}/5")
        lines.append(f"* **Telemetry:** {r['tokens_generated']} tokens in {r['latency_sec']}s ({r['tokens_per_sec']:.1f} tok/s) | VRAM: {r['vram_mb']} MB")
        lines.append("* **Generated Output:**")
        lines.append("```text")
        lines.append(r["generated_text"].strip())
        lines.append("```\n")
        lines.append("---\n")

    with open(OUTPUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

async def main():
    ws_uri = "ws://127.0.0.1:8020/api/v1/guardian/ws/visualize"

    # Load baseline scores
    baseline_map: Dict[str, int] = {}
    if os.path.exists(BASELINE_JSON):
        try:
            with open(BASELINE_JSON, "r", encoding="utf-8") as f:
                bdata = json.load(f)
                for item in bdata.get("results", []):
                    baseline_map[item["id"]] = item.get("rubric", {}).get("total_score", 0)
        except Exception as e:
            print(f"[!] Warning reading baseline: {e}")

    # Load previously finished questions if resuming
    existing_results: Dict[str, Any] = {}
    if os.path.exists(OUTPUT_JSON):
        try:
            with open(OUTPUT_JSON, "r", encoding="utf-8") as f:
                odata = json.load(f)
                for item in odata.get("results", []):
                    existing_results[item["id"]] = item
        except Exception:
            pass

    print("=" * 75)
    print("ORBIT GUARDIAN: 50-QUESTION POST-TRAINING BENCHMARK SUITE")
    print(f"Total Questions: {len(QUESTIONS_50)} | Previously Cached: {len(existing_results)}")
    print("Target Architecture: Fine-Tuned Merged fp16 Weights on CUDA")
    print("=" * 75, flush=True)

    all_results: List[Dict[str, Any]] = []

    for q in QUESTIONS_50:
        qid = q["id"]
        base_score = baseline_map.get(qid, 0)
        if qid in existing_results:
            print(f"[*] [{qid}/50] Loaded from cached run: {q['title']} (Score: {existing_results[qid]['rubric']['total_score']}/100)")
            all_results.append(existing_results[qid])
        else:
            res = await run_single_q(ws_uri, q, base_score)
            existing_results[qid] = res
            all_results.append(res)

            # Persist JSON
            with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
                json.dump({
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "completed_count": len(all_results),
                    "total_questions": len(QUESTIONS_50),
                    "results": all_results
                }, f, indent=2)

            # Update master MD
            generate_markdown_report(all_results)
            await asyncio.sleep(0.3)

    generate_markdown_report(all_results)
    total_new = sum(r["rubric"]["total_score"] for r in all_results)
    total_base = sum(r.get("baseline_score", 0) for r in all_results)

    print("\n" + "=" * 75)
    print("50-QUESTION BENCHMARK COMPLETE!")
    print(f"Baseline Score: {total_base} / 5000 ({total_base/50:.1f}%)")
    print(f"Post-Tuning Score: {total_new} / 5000 ({total_new/50:.1f}%)")
    print(f"Net Score Improvement: +{total_new - total_base} points")
    print(f"Full Report: {OUTPUT_MD}")
    print("=" * 75, flush=True)

if __name__ == "__main__":
    asyncio.run(main())
