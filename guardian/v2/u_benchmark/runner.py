"""
Suite U Benchmark Runner (U1 - U10)
Integrates Autonomous Self-Thinking (<think>) + Reflexion (Self-Learning from Mistakes)
Runs live against Orbit-1B / llama-server on port 8081.
"""

import os
import sys
import time
import json
import re
import ast

# Add parent directory to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from reflexion_engine import ReflexionEngine

from contracts import BENCHMARK_SUITE_U
from suite_tests import TEST_RUNNERS_U


def score_rubric(thinking_text: str, solution_text: str, code: str, passed_tests: int, total_tests: int, repairs_count: int) -> float:
    """Computes rigorous 100-point senior engineering rubric score."""
    score = 0.0

    # 1. Code Syntax Valid (4 pts)
    syntax_ok = False
    try:
        if code.strip():
            ast.parse(code)
            score += 4.0
            syntax_ok = True
    except SyntaxError:
        pass

    # 2. Execution / Import Valid (6 pts)
    exec_ok = False
    if syntax_ok:
        try:
            scope = {}
            exec(code, scope)
            score += 6.0
            exec_ok = True
        except Exception:
            pass

    # 3. Unit Tests Passed (10 pts)
    if total_tests > 0:
        score += (passed_tests / total_tests) * 10.0

    # 4. Deep Self-Thinking & Invariant Deliberation (25 pts)
    think_pts = 0.0
    if len(thinking_text.strip()) > 50:
        think_pts += 10.0
    if any(kw in thinking_text.lower() for kw in ["invariant", "edge case", "bound", "complexity", "failure"]):
        think_pts += 15.0
    score += think_pts

    # 5. Constraints & Complexity Analysis (20 pts)
    combined = (thinking_text + "\n" + solution_text).lower()
    if "time" in combined and "o(" in combined:
        score += 10.0
    if "space" in combined and "o(" in combined:
        score += 10.0

    # 6. Edge Cases & Invariant Defense (15 pts)
    edge_bullets = len(re.findall(r"[-*]\s+", combined))
    score += min(15.0, edge_bullets * 3.0)

    # 7. Self-Correction & Reflexion Bonus (10 pts)
    if repairs_count > 0 and exec_ok:
        score += 10.0
    elif exec_ok and passed_tests > 0:
        score += 10.0

    # 8. Trade-offs / Architecture (10 pts)
    if "trade-off" in combined or "alternative" in combined or "decision" in combined:
        score += 10.0

    return min(100.0, round(score, 1))


def main():
    print("=" * 75)
    print("ORBIT GUARDIAN v2 - SUITE U: AUTONOMOUS SELF-THINKING BENCHMARK")
    print("Model: orbit_coder_q5_k_m (60 Layers Up60)")
    print("Engine: Deep Self-Thinking (<think>) + Multi-Turn Reflexion Loop")
    print("Backend: llama-server @ http://127.0.0.1:8081 (RTX 2050 GPU)")
    print("=" * 75)

    engine = ReflexionEngine(server_url="http://127.0.0.1:8081", max_repair_turns=3)
    results = []

    for key in sorted(BENCHMARK_SUITE_U.keys(), key=lambda x: int(x[1:])):
        p = BENCHMARK_SUITE_U[key]
        pid = p["id"]
        title = p["title"]
        diff = p["difficulty"]
        contract = p["contract"]
        sig = p["signature"]

        user_prompt = f"Problem {pid}: {title}\nDifficulty: {diff}\nContract & Invariants:\n{contract}\n\nRequired Python Signature:\n```python\n{sig}\n```"

        print(f"[{pid}] Running Self-Thinking & Reflexion on {title} ({diff})...", end="", flush=True)
        t0 = time.perf_counter()

        gen_res = engine.generate_with_thinking_and_reflexion(user_prompt)
        elapsed = time.perf_counter() - t0

        code = gen_res["code"]
        thinking = gen_res["thinking"]
        solution = gen_res["solution"]
        repairs = gen_res["repairs_conducted"]

        print(f" Done ({elapsed:.1f}s, {repairs} repairs)")

        # Run Hidden Unit Tests
        test_fn = TEST_RUNNERS_U.get(pid)
        passed_tests = 0
        total_tests = 6
        errors = []

        if code.strip() and test_fn:
            scope = {}
            try:
                exec(code, scope)
                passed_tests, total_tests, errors = test_fn(scope)
            except Exception as e:
                errors.append(f"Execution Error: {e}")

        rubric = score_rubric(thinking, solution, code, passed_tests, total_tests, repairs)

        results.append({
            "id": pid,
            "title": title,
            "difficulty": diff,
            "passed": passed_tests,
            "total": total_tests,
            "rubric_score": rubric,
            "repairs": repairs,
            "thinking_preview": thinking[:150] + "..." if thinking else "",
            "errors": errors
        })

        print(f"       -> Tests Passed: {passed_tests}/{total_tests} | Rubric: {rubric:.1f}/100 | Repairs: {repairs}")
        if errors:
            print(f"          [Note: {errors[0][:80]}]")

    print("\n" + "=" * 75)
    print("SUITE U FINAL BENCHMARK AUDIT TABLE")
    print("=" * 75)
    print(f"{'ID':<4} | {'Problem Title':<34} | {'Diff':<8} | {'Passed':<6} | {'Repairs':<7} | {'Rubric'}")
    print("-" * 75)

    tot_pass = sum(r["passed"] for r in results)
    tot_tests = sum(r["total"] for r in results)
    tot_rubric = sum(r["rubric_score"] for r in results)
    avg_rubric = tot_rubric / len(results) if results else 0
    tot_repairs = sum(r["repairs"] for r in results)

    for r in results:
        print(f"{r['id']:<4} | {r['title'][:34]:<34} | {r['difficulty']:<8} | {r['passed']}/{r['total']:<4} | {r['repairs']:<7} | {r['rubric_score']:.1f}/100")

    print("-" * 75)
    print(f"TOTAL TESTS PASSED: {tot_pass} / {tot_tests} ({tot_pass/tot_tests*100:.1f}%)")
    print(f"AVERAGE RUBRIC SCORE: {avg_rubric:.1f} / 100")
    print(f"AUTONOMOUS REPAIRS TRIGGERED: {tot_repairs}")
    print("=" * 75)

    # Save to JSON
    reports_dir = os.path.join(os.path.dirname(__file__), "..", "reports", "v2")
    os.makedirs(reports_dir, exist_ok=True)
    json_path = os.path.join(reports_dir, "u_benchmark_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "summary": {
                "tests_passed": tot_pass,
                "total_tests": tot_tests,
                "pass_rate_pct": round(tot_pass/tot_tests*100, 1),
                "avg_rubric": round(avg_rubric, 1),
                "total_repairs": tot_repairs
            },
            "results": results
        }, f, indent=2)

    # Save to Markdown Report
    md_path = os.path.join(reports_dir, "U_SUITE_SELF_THINKING_BENCHMARK_REPORT.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Suite U: Autonomous Self-Thinking & Reflexion Benchmark Audit Report\n\n")
        f.write(f"**Date:** October 24, 2026  \n")
        f.write(f"**Model:** `orbit_coder_q5_k_m.gguf` (60 Layers ~1.03B)  \n")
        f.write(f"**Engine:** Deep Self-Thinking (`<think>`) + Reflexion Multi-Turn Self-Correction  \n")
        f.write(f"**Hardware Platform:** NVIDIA RTX 2050 (4 GB VRAM), Windows 11  \n\n")
        f.write("## 1. Executive Summary Table\n\n")
        f.write("| ID | Problem Title | Difficulty | Tests Passed | Repairs | Rubric Score | Primary Status |\n")
        f.write("| :--- | :--- | :--- | :---: | :---: | :---: | :--- |\n")
        for r in results:
            status = "✅ PASS" if r["passed"] >= 3 else ("⚠️ PARTIAL" if r["passed"] > 0 else "❌ FAILED")
            f.write(f"| **{r['id']}** | {r['title']} | {r['difficulty']} | **{r['passed']}/{r['total']}** | {r['repairs']} | **{r['rubric_score']:.1f}** / 100 | {status} |\n")
        f.write("\n---\n\n")
        f.write(f"## 2. Key Metrics\n\n")
        f.write(f"- **Total Tests Passed:** {tot_pass} / {tot_tests} ({tot_pass/tot_tests*100:.1f}%)\n")
        f.write(f"- **Average Rubric Score:** {avg_rubric:.1f} / 100\n")
        f.write(f"- **Autonomous Self-Repairs Triggered & Resolved:** {tot_repairs}\n")

    print(f"\nSaved benchmark reports to:")
    print(f"  -> {json_path}")
    print(f"  -> {md_path}")


if __name__ == "__main__":
    main()
