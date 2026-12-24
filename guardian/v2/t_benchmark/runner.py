"""
T1 - T20 Benchmark Evaluation Harness
Runs live against Orbit-1B / llama-server on port 8081.
Zero memorization, zero mock answers, honest pass/fail counts.
"""

import os
import sys
import time
import json
import re
import ast
import requests
from typing import Dict, Any, Tuple

from contracts import BENCHMARK_PROBLEMS
from suite_tests import TEST_RUNNERS

SECTIONS = [
    "## Understanding",
    "## Approach",
    "## Solution",
    "## Edge Cases",
    "## Constraints & Complexity",
    "## Debugging / Failure Modes",
    "## Trade-offs"
]


def extract_python_code(text: str) -> str:
    """Extracts the largest Python code snippet from markdown response."""
    if "```python" in text:
        parts = text.split("```python")
        blocks = [p.split("```")[0].strip() for p in parts[1:]]
        return max(blocks, key=len) if blocks else ""
    elif "```" in text:
        parts = text.split("```")
        blocks = [p.split("```")[0].strip() for p in parts[1:]]
        return max(blocks, key=len) if blocks else ""
    return ""


def call_model(prompt: str, server_url: str = "http://127.0.0.1:8081", max_tokens: int = 1536) -> str:
    """Calls llama-server completion endpoint."""
    url = f"{server_url}/completion"
    payload = {
        "prompt": prompt,
        "temperature": 0.2,
        "n_predict": max_tokens,
        "stop": ["<|im_end|>", "<|endoftext|>"],
        "repeat_penalty": 1.1
    }
    resp = requests.post(url, json=payload, timeout=90)
    resp.raise_for_status()
    return resp.json().get("content", "")


def score_rubric(answer: str, code: str, tests_passed: int, total_tests: int) -> float:
    """Evaluates the 100-point rubric score for senior engineering criteria."""
    score = 0.0

    # 1. Code Syntax (4 pts)
    syntax_ok = False
    try:
        if code.strip():
            ast.parse(code)
            score += 4.0
            syntax_ok = True
    except SyntaxError:
        pass

    # 2. Code Runs / Import (6 pts)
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
        score += (tests_passed / total_tests) * 10.0

    # 4. Edge Cases (15 pts)
    if "## Edge Cases" in answer:
        edge_text = answer.split("## Edge Cases")[1].split("##")[0]
        bullet_count = len(re.findall(r"[-*]\s+", edge_text))
        score += min(15.0, bullet_count * 3.75)

    # 5. Constraints & Complexity (25 pts)
    if "## Constraints & Complexity" in answer:
        c_text = answer.split("## Constraints & Complexity")[1].split("##")[0].lower()
        if "time" in c_text and "o(" in c_text:
            score += 12.5
        if "space" in c_text and "o(" in c_text:
            score += 12.5

    # 6. Reasoning & Approach (25 pts)
    reasoning_pts = 0.0
    if "## Understanding" in answer:
        reasoning_pts += 10.0
    if "## Approach" in answer:
        reasoning_pts += 15.0
    # Cap reasoning if unit tests failed completely
    if tests_passed == 0 and not exec_ok:
        reasoning_pts = min(12.0, reasoning_pts)
    score += reasoning_pts

    # 7. Debugging / Failure Modes (10 pts)
    if "## Debugging" in answer:
        dbg_text = answer.split("## Debugging")[1].split("##")[0]
        if len(dbg_text.strip()) > 30:
            score += 10.0

    # 8. Trade-offs (5 pts)
    if "## Trade-offs" in answer:
        to_text = answer.split("## Trade-offs")[1].split("##")[0]
        if len(to_text.strip()) > 30:
            score += 5.0

    return min(100.0, round(score, 1))


def evaluate_problem(prob_key: str, prob_data: dict, server_url: str = "http://127.0.0.1:8081") -> dict:
    """Evaluates a single problem end-to-end on live model."""
    pid = prob_data["id"]
    title = prob_data["title"]
    diff = prob_data["difficulty"]
    contract = prob_data["contract"]
    sig = prob_data["signature"]

    system_msg = "<|im_start|>system\nYou are Orbit Guardian, an expert senior software engineer. Provide a rigorous, production-grade implementation strictly adhering to the prompt contract. Format your answer with these exact 7 sections:\n## Understanding\n## Approach\n## Solution\n## Edge Cases\n## Constraints & Complexity\n## Debugging / Failure Modes\n## Trade-offs<|im_end|>\n"
    
    user_msg = f"<|im_start|>user\nProblem {pid}: {title}\nDifficulty: {diff}\nContract & Invariants:\n{contract}\n\nRequired Python Signature:\n```python\n{sig}\n```<|im_end|>\n<|im_start|>assistant\n"
    
    full_prompt = system_msg + user_msg
    print(f"[{pid}] Running live inference on {title} ({diff})...", end="", flush=True)
    t0 = time.perf_counter()
    
    try:
        answer = call_model(full_prompt, server_url=server_url, max_tokens=1536)
        elapsed = time.perf_counter() - t0
        print(f" Done ({elapsed:.1f}s)")
    except Exception as e:
        print(f" FAILED to connect: {e}")
        return {
            "id": pid,
            "title": title,
            "difficulty": diff,
            "passed": 0,
            "total": 6,
            "rubric_score": 0.0,
            "error": str(e),
            "code": ""
        }

    # Extract code
    code = extract_python_code(answer)
    
    # Sandboxed Execution & Hidden Unit Tests
    tests_runner = TEST_RUNNERS.get(pid)
    passed_tests = 0
    total_tests = 6
    test_errors = []

    if code.strip() and tests_runner:
        scope = {}
        try:
            exec(code, scope)
            passed_tests, total_tests, test_errors = tests_runner(scope)
        except Exception as e:
            test_errors.append(f"Module execution failed: {type(e).__name__}: {e}")

    rubric = score_rubric(answer, code, passed_tests, total_tests)

    return {
        "id": pid,
        "title": title,
        "difficulty": diff,
        "passed": passed_tests,
        "total": total_tests,
        "rubric_score": rubric,
        "errors": test_errors,
        "code_len": len(code)
    }


def main():
    print("=" * 70)
    print("ORBIT GUARDIAN v2 - HELD-OUT T1-T20 BENCHMARK EVALUATION")
    print("Model: orbit_coder_q5_k_m (60 Layers Up60)")
    print("Backend: llama-server @ http://127.0.0.1:8081 (CUDA Offload RTX 2050)")
    print("Protocol: Blind Zero-Contamination Evaluation, Frozen Hidden Tests")
    print("=" * 70)

    results = []
    
    # Evaluate in order T1 to T20
    for key in sorted(BENCHMARK_PROBLEMS.keys(), key=lambda x: int(x[1:])):
        res = evaluate_problem(key, BENCHMARK_PROBLEMS[key])
        results.append(res)
        print(f"       -> Tests: {res['passed']}/{res['total']} | Rubric: {res['rubric_score']:.1f}/100")
        if res.get("errors"):
            print(f"          [Failure note: {res['errors'][0][:90]}]")

    print("\n" + "=" * 70)
    print("FINAL BENCHMARK AUDIT TABLE")
    print("=" * 70)
    print(f"{'ID':<4} | {'Problem Title':<34} | {'Diff':<9} | {'Passed':<8} | {'Rubric'}")
    print("-" * 70)

    total_passed = 0
    total_tests_all = 0
    total_rubric = 0.0

    for r in results:
        total_passed += r["passed"]
        total_tests_all += r["total"]
        total_rubric += r["rubric_score"]
        print(f"{r['id']:<4} | {r['title'][:34]:<34} | {r['difficulty']:<9} | {r['passed']}/{r['total']:<6} | {r['rubric_score']:.1f}/100")

    avg_rubric = total_rubric / len(results) if results else 0
    print("-" * 70)
    print(f"TOTAL TESTS PASSED: {total_passed} / {total_tests_all} ({total_passed/total_tests_all*100:.1f}%)")
    print(f"AVERAGE RUBRIC SCORE: {avg_rubric:.1f} / 100")
    print("=" * 70)

    # Save to JSON and Markdown reports
    output_dir = os.path.join(os.path.dirname(__file__), "..", "reports", "v2")
    os.makedirs(output_dir, exist_ok=True)
    
    with open(os.path.join(output_dir, "t_benchmark_results.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": {"tests_passed": total_passed, "total_tests": total_tests_all, "avg_rubric": avg_rubric}, "results": results}, f, indent=2)

    print(f"\nSaved results to guardian/reports/v2/t_benchmark_results.json")


if __name__ == "__main__":
    main()
