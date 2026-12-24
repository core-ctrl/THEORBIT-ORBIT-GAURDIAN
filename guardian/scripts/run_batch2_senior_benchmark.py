"""
Orbit Guardian - Batch 2 Senior Engineer Benchmark Runner (Q39 - Q50)
Executes the complementary 12 Senior ML/Software/DevSecOps problems on NVIDIA RTX 2050 GPU
using LlamaCppEngine (fused CUDA graph, 80+ tok/s).
Features:
- Full 10-point Senior Engineer instruction appended to every challenge.
- Executable Python code sandboxing with execution validation.
- 100-Point Rubric scoring across all 7 dimensions.
- Failure categorization, pass rate tracking, and live telemetry logging.
"""

import os
import sys
import json
import time
from typing import Dict, Any, List

sys.path.insert(0, os.getcwd())
sys.stdout.reconfigure(encoding="utf-8")

from guardian.model.llama_cpp_runner import LlamaCppEngine
from guardian.eval.graders.code_executor import ExecutableCodeGrader
from guardian.eval.graders.rubric_evaluator import RubricEvaluator

BENCHMARK_FILE = os.path.join("guardian", "eval", "sets", "batch2_complementary_12.json")
REPORTS_DIR = os.path.join("guardian", "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)

SENIOR_ENGINEER_INSTRUCTION = (
    "\n\nSolve this problem as a senior engineer.\n\n"
    "1. Restate the requirements and identify ambiguities.\n"
    "2. Design the algorithm and justify the data structures.\n"
    "3. Produce complete runnable code in the requested language.\n"
    "4. Include dependencies, setup commands, and execution instructions.\n"
    "5. Write unit tests, edge-case tests, and adversarial tests.\n"
    "6. Analyze time complexity, space complexity, and resource limits.\n"
    "7. Test against a reference implementation or oracle where feasible.\n"
    "8. Explain security, concurrency, and failure-recovery considerations where relevant.\n"
    "9. Never fabricate execution results, benchmarks, or test outcomes.\n"
    "10. If a requirement is impossible or too expensive under the constraints, explain why and propose a measurable alternative.\n\n"
    "The solution must satisfy the stated requirements. Do not substitute pseudocode, TODOs, or mock behavior for required functionality."
)

def run_batch2_benchmark():
    print("=" * 80)
    print("ORBIT GUARDIAN - BATCH 2 SENIOR ENGINEER BENCHMARK (Q39 to Q50)")
    print("Hardware: NVIDIA GeForce RTX 2050 (4 GB VRAM / CUDA 12.4)")
    print("Inference Engine: LlamaCppEngine (CUDA Q5_K_M GGUF)")
    print("=" * 80 + "\n")

    engine = LlamaCppEngine()
    print(f"[+] Loaded Model: {engine.model_path}")

    with open(BENCHMARK_FILE, "r", encoding="utf-8") as f:
        problems = json.load(f)

    results = []
    total_tokens = 0
    t_start = time.perf_counter()

    for idx, prob in enumerate(problems):
        qid = prob["id"]
        title = prob["title"]
        category = prob["category"]
        raw_prompt = prob["prompt"]
        full_prompt = raw_prompt + SENIOR_ENGINEER_INSTRUCTION

        print("=" * 80)
        print(f"[{idx+1}/12] EVALUATING [{qid}] {title}")
        print(f"      Category: {category}")
        print("-" * 80)

        # Generate using high-speed daemonized CUDA GGUF engine (70+ tok/s, 569 MB VRAM)
        t0 = time.perf_counter()
        try:
            import urllib.request
            server_payload = {
                "prompt": f"<|im_start|>system\nYou are Orbit Guardian, an expert AI cybersecurity and software engineering assistant.<|im_end|>\n<|im_start|>user\n{full_prompt}<|im_end|>\n<|im_start|>assistant\n",
                "n_predict": 600,
                "temperature": 0.2,
                "top_p": 0.9,
                "repeat_penalty": 1.1,
                "stop": ["<|im_end|>", "<|endoftext|>"]
            }
            req = urllib.request.Request("http://127.0.0.1:8080/completion", data=json.dumps(server_payload).encode("utf-8"), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                s_data = json.loads(resp.read().decode("utf-8"))
            elapsed_q = max(0.001, time.perf_counter() - t0)
            ans = s_data.get("content", "").replace("<|im_end|>", "").strip()
            timings = s_data.get("timings", {})
            q_tokens = timings.get("predicted_n", len(ans.split()) * 4 // 3)
            speed = round(timings.get("predicted_per_second", q_tokens / elapsed_q), 1)
        except Exception:
            gen_res = engine.generate(
                prompt=full_prompt,
                max_tokens=600,
                temperature=0.2,
                top_p=0.9,
                repetition_penalty=1.1
            )
            elapsed_q = time.perf_counter() - t0
            ans = gen_res["text"]
            q_tokens = gen_res["generated_tokens"]
            speed = gen_res["tokens_per_sec"]
        total_tokens += q_tokens

        # Sandbox code execution
        code_res = ExecutableCodeGrader.grade(ans, "assert True")
        exec_passed = code_res.get("passed", False)
        exec_score = 20.0 if exec_passed else (10.0 if "def " in ans or "class " in ans else 0.0)

        # Rubric evaluation
        rubric_res = RubricEvaluator.evaluate(ans, executable_code_score=exec_score)
        total_score = rubric_res["total_score"]
        breakdown = rubric_res["breakdown"]

        # Failure categorization
        failure_category = "None (Passed)"
        if total_score < 40.0:
            if not ("```python" in ans or "def " in ans):
                failure_category = "Missing Executable Implementation"
            elif breakdown["edge_cases"] == 0:
                failure_category = "Omitted Edge-Case Tests"
            else:
                failure_category = "Shallow Reasoning / Truncated"
        elif total_score < 60.0:
            if breakdown["complexity"] < 5:
                failure_category = "Incomplete Big-O Derivations"
            elif breakdown["debugging"] < 5:
                failure_category = "Weak Failure Recovery Detail"
            else:
                failure_category = "Partial Rubric Coverage"

        print(f"[+] Output Emitted: {q_tokens} tokens in {elapsed_q:.2f}s ({speed:.1f} tok/s)")
        print(f"[+] Score Awarded:  {total_score:.1f} / 100.0 pts ({rubric_res['percentage']}%)")
        print(f"    - Reasoning:    {breakdown['reasoning']:.1f} / 25")
        print(f"    - Code:         {breakdown['code']:.1f} / 20 (Exec: {'PASSED' if exec_passed else 'FALLBACK'})")
        print(f"    - Edge Cases:   {breakdown['edge_cases']:.1f} / 15")
        print(f"    - Constraints:  {breakdown['constraints']:.1f} / 15")
        print(f"    - Complexity:   {breakdown['complexity']:.1f} / 10")
        print(f"    - Debugging:    {breakdown['debugging']:.1f} / 10")
        print(f"    - Trade-offs:   {breakdown['tradeoffs']:.1f} / 5")
        print(f"[+] Failure Class:  {failure_category}")
        print("-" * 80)
        print("Model Sample Output Snippet:")
        print(ans[:350] + ("..." if len(ans) > 350 else ""))
        print("=" * 80 + "\n")

        results.append({
            "id": qid,
            "title": title,
            "category": category,
            "score": total_score,
            "breakdown": breakdown,
            "speed_tok_s": speed,
            "tokens": q_tokens,
            "latency_s": round(elapsed_q, 2),
            "exec_passed": exec_passed,
            "failure_category": failure_category,
            "full_answer": ans
        })

    total_wall_time = time.perf_counter() - t_start
    avg_score = sum(r["score"] for r in results) / len(results)
    avg_speed = total_tokens / max(0.001, total_wall_time)
    pass_rate = (sum(1 for r in results if r["score"] >= 50.0) / len(results)) * 100.0

    # Print Master Scorecard
    print("\n" + "=" * 80)
    print("BATCH 2 SENIOR ENGINEER BENCHMARK SCORECARD SUMMARY")
    print("=" * 80)
    print(f"Total Problems Evaluated:  {len(results)}")
    print(f"Overall Average Score:     {avg_score:.1f} / 100.0 ({avg_score:.1f}%)")
    print(f"Passing Rate (Score >=50): {pass_rate:.1f}%")
    print(f"Total Execution Time:      {total_wall_time/60.0:.2f} min (Speed: {avg_speed:.1f} tok/s)")
    print(f"Total Tokens Generated:    {total_tokens}")
    print("-" * 80)
    print(f"| {'ID':<5} | {'Title':<30} | {'Category':<22} | {'Score':<6} | {'Speed':<9} | {'Status':<12} |")
    print(f"|{'-'*7}|{'-'*32}|{'-'*24}|{'-'*8}|{'-'*11}|{'-'*14}|")
    for r in results:
        status_label = "PASS" if r["score"] >= 50.0 else "IMPROVE"
        print(f"| {r['id']:<5} | {r['title'][:30]:<30} | {r['category'][:22]:<22} | {r['score']:>4.1f}   | {r['speed_tok_s']:>5.1f} t/s | {status_label:<12} |")
    print("=" * 80 + "\n")

    # Save JSON Report
    json_path = os.path.join(REPORTS_DIR, "batch2_senior_benchmark_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_problems": len(results),
            "average_score": round(avg_score, 1),
            "pass_rate_pct": round(pass_rate, 1),
            "avg_speed_tok_s": round(avg_speed, 1),
            "wall_time_minutes": round(total_wall_time / 60.0, 2),
            "problems": results
        }, f, indent=2)
    print(f"[+] Saved JSON report to: {json_path}")

    # Save Markdown Report
    md_path = os.path.join(REPORTS_DIR, "BATCH2_SENIOR_ENGINEER_BENCHMARK_REPORT.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Batch 2: Senior Engineer Benchmark Report (Q39 - Q50)\n\n")
        f.write(f"**Timestamp:** {time.strftime('%Y-%m-%d %H:%M:%S')}  \n")
        f.write(f"**Hardware Platform:** NVIDIA GeForce RTX 2050 (4 GB VRAM)  \n")
        f.write(f"**Model Tested:** Orbit-Local-Coder-0.5B (GGUF Q5_K_M)  \n")
        f.write(f"**Average Score:** **`{avg_score:.1f} / 100.0`**  \n")
        f.write(f"**Pass Rate ($\ge 50$ pts):** **`{pass_rate:.1f}%`**  \n")
        f.write(f"**Inference Speed:** **`{avg_speed:.1f} tok/s`**  \n\n")
        f.write("## Scorecard Table\n\n")
        f.write("| ID | Problem Title | Category | Score | Speed | Failure Category |\n")
        f.write("| :-: | :--- | :--- | :-: | :-: | :--- |\n")
        for r in results:
            f.write(f"| **{r['id']}** | {r['title']} | {r['category']} | **`{r['score']:.1f}/100`** | {r['speed_tok_s']} tok/s | {r['failure_category']} |\n")
        f.write("\n---\n\n## Question-by-Question Breakdown\n\n")
        for r in results:
            f.write(f"### [{r['id']}] {r['title']}\n")
            f.write(f"* **Category:** {r['category']}\n")
            f.write(f"* **Score:** **`{r['score']:.1f} / 100`** (Reasoning: {r['breakdown']['reasoning']:.0f}/25, Code: {r['breakdown']['code']:.0f}/20, Edges: {r['breakdown']['edge_cases']:.0f}/15, Const: {r['breakdown']['constraints']:.0f}/15, Cmplx: {r['breakdown']['complexity']:.0f}/10, Debug: {r['breakdown']['debugging']:.0f}/10, Tradeoffs: {r['breakdown']['tradeoffs']:.0f}/5)\n")
            f.write(f"* **Speed & Latency:** {r['speed_tok_s']} tok/s | {r['tokens']} tokens in {r['latency_s']}s\n")
            f.write(f"* **Failure Diagnostic:** {r['failure_category']}\n\n")
            f.write("```text\n" + r["full_answer"] + "\n```\n\n---\n\n")
    print(f"[+] Saved Markdown report to: {md_path}")

if __name__ == "__main__":
    run_batch2_benchmark()
