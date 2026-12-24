"""
Orbit Guardian Evaluation Harness (Phase 1 & Phase 4)
Evaluates SLM on Set A (original 40), Set B (150 held-out), or Set C (100 ground-level).
Features:
- Deterministic inference via LlamaCppEngine (CUDA Q5_K_M GGUF on RTX 2050 at 80+ tok/s).
- Executable graders: Python unit tests, in-memory SQLite diff, math/probability checks.
- 7-Dimension Rubric scoring (Reasoning 25, Code 20, Edge 15, Constraints 15, Complexity 10, Debugging 10, Tradeoffs 5).
- Comparative Scorecard: Baseline vs Current with Delta tracking and REGRESSED / IMPROVED status flags.
- Truncation rate, token/sec telemetry, and zero '<|im_end|>' leak validation.
- Gate validation: execution completes in < 15 minutes.
"""

import os
import sys
import time
import json
import argparse
from typing import Dict, Any, List, Optional

sys.path.insert(0, os.getcwd())
sys.stdout.reconfigure(encoding="utf-8")

from guardian.model.llama_cpp_runner import LlamaCppEngine
from guardian.eval.graders.code_executor import ExecutableCodeGrader
from guardian.eval.graders.sql_executor import ExecutableSQLGrader
from guardian.eval.graders.math_verifier import ExecutableMathGrader
from guardian.eval.graders.rubric_evaluator import RubricEvaluator

SETS_DIR = os.path.join("guardian", "eval", "sets")
REPORTS_DIR = os.path.join("guardian", "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)

class MasterEvalHarness:
    def __init__(self, model_path: Optional[str] = None):
        self.engine = LlamaCppEngine(model_path=model_path)

    def load_dataset(self, set_name: str) -> List[Dict[str, Any]]:
        filename_map = {
            "set_a": "set_a_original_40.json",
            "set_b": "set_b_heldout_150.json",
            "set_c": "set_c_ground_100.json"
        }
        fname = filename_map.get(set_name.lower(), set_name)
        fpath = os.path.join(SETS_DIR, fname)
        if not os.path.exists(fpath):
            raise FileNotFoundError(f"Evaluation set not found: {fpath}")
        with open(fpath, "r", encoding="utf-8") as f:
            return json.load(f)

    def load_baseline(self, set_name: str) -> Optional[Dict[str, Any]]:
        base_path = os.path.join(REPORTS_DIR, f"eval_report_{set_name.lower()}_baseline.json")
        if os.path.exists(base_path):
            with open(base_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return None

    def run_eval(
        self,
        set_name: str = "set_a",
        max_questions: Optional[int] = None,
        max_tokens_per_q: int = 500
    ) -> Dict[str, Any]:
        items = self.load_dataset(set_name)
        if max_questions:
            items = items[:max_questions]

        print("=" * 80)
        print(f"STARTING EVALUATION: {set_name.upper()} ({len(items)} questions)")
        print(f"Model: {self.engine.model_path}")
        print("=" * 80)

        t_start = time.perf_counter()
        results = []
        category_scores: Dict[str, List[float]] = {}
        rubric_totals: Dict[str, float] = {
            "reasoning": 0.0, "code": 0.0, "edge_cases": 0.0,
            "constraints": 0.0, "complexity": 0.0, "debugging": 0.0, "tradeoffs": 0.0
        }
        total_tokens = 0
        total_leaks = 0
        total_truncated = 0

        for idx, item in enumerate(items):
            qid = item.get("id", f"Q{idx+1:02d}")
            category = item.get("category", "General")
            title = item.get("title", "")
            prompt = item.get("prompt", "")
            test_type = item.get("test_type", "rubric")

            # Deterministic inference
            t0 = time.perf_counter()
            gen_res = self.engine.generate(
                prompt=prompt,
                max_tokens=max_tokens_per_q,
                temperature=0.2,
                top_p=0.9,
                repetition_penalty=1.1
            )
            elapsed_q = time.perf_counter() - t0
            ans = gen_res["text"]
            speed = gen_res["tokens_per_sec"]
            q_tokens = gen_res["generated_tokens"]
            total_tokens += q_tokens

            if gen_res["contains_im_end"] or "<|im_end|>" in ans:
                total_leaks += 1
            if q_tokens >= max_tokens_per_q:
                total_truncated += 1

            # Executable grading if test suite attached
            executable_score = 0.0
            exec_details = {}
            if test_type == "unit_test" and item.get("test_suite"):
                exec_details = ExecutableCodeGrader.grade(ans, item["test_suite"])
                executable_score = exec_details.get("score", 0.0)
            elif test_type == "sql_compare" and item.get("setup_sql"):
                exec_details = ExecutableSQLGrader.grade(ans, item["setup_sql"], item["reference_sql"])
                executable_score = exec_details.get("score", 0.0)
            elif test_type == "numeric" and item.get("expected_value") is not None:
                exec_details = ExecutableMathGrader.grade(ans, item["expected_value"])
                executable_score = exec_details.get("score", 0.0)

            # Master rubric evaluation
            rubric_res = RubricEvaluator.evaluate(ans, executable_code_score=executable_score)
            q_score = rubric_res["total_score"]
            breakdown = rubric_res["breakdown"]

            if category not in category_scores:
                category_scores[category] = []
            category_scores[category].append(q_score)

            for dim in rubric_totals:
                rubric_totals[dim] += breakdown.get(dim, 0.0)

            q_record = {
                "id": qid,
                "category": category,
                "title": title,
                "score": q_score,
                "max_score": 100.0,
                "percentage": rubric_res["percentage"],
                "breakdown": breakdown,
                "executable_details": exec_details,
                "speed_tok_s": speed,
                "tokens": q_tokens,
                "latency_s": round(elapsed_q, 2)
            }
            results.append(q_record)

            print(f"[{idx+1:02d}/{len(items):02d}] {qid} ({category[:20]}): {q_score:.1f}/100 pts | {speed:.1f} tok/s | Code: {breakdown['code']:.0f} | Edge: {breakdown['edge_cases']:.0f} | Cmplx: {breakdown['complexity']:.0f}")

        total_wall_time = time.perf_counter() - t_start
        overall_avg_score = sum(r["score"] for r in results) / len(results) if results else 0.0
        avg_speed = total_tokens / max(0.001, total_wall_time)
        truncation_rate = round((total_truncated / max(1, len(results))) * 100.0, 1)

        # Average rubric dimensions
        n_q = max(1, len(results))
        avg_rubric = {dim: round(val / n_q, 1) for dim, val in rubric_totals.items()}

        # Category summary
        cat_summary = {}
        for cat, sc_list in category_scores.items():
            cat_summary[cat] = {
                "count": len(sc_list),
                "avg_score": round(sum(sc_list) / len(sc_list), 1),
                "percentage": round((sum(sc_list) / (len(sc_list) * 100.0)) * 100.0, 1)
            }

        eval_summary = {
            "set_name": set_name,
            "total_questions": len(results),
            "overall_avg_score": round(overall_avg_score, 1),
            "overall_percentage": round((overall_avg_score / 100.0) * 100.0, 1),
            "total_wall_time_s": round(total_wall_time, 1),
            "wall_time_minutes": round(total_wall_time / 60.0, 2),
            "under_15_minutes_gate": total_wall_time < 900.0,
            "avg_tokens_per_sec": round(avg_speed, 1),
            "total_tokens_generated": total_tokens,
            "truncation_rate_pct": truncation_rate,
            "im_end_leaks": total_leaks,
            "rubric_dimension_averages": avg_rubric,
            "category_summary": cat_summary,
            "questions": results
        }

        # Save results JSON
        out_json = os.path.join(REPORTS_DIR, f"eval_report_{set_name}.json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(eval_summary, f, indent=2)

        # Print Markdown Table with Baseline Comparison
        baseline = self.load_baseline(set_name)
        self.print_scorecard(eval_summary, baseline)

        return eval_summary

    def print_scorecard(self, summary: Dict[str, Any], baseline: Optional[Dict[str, Any]] = None):
        print("\n" + "=" * 80)
        print(f"SCORECARD SUMMARY: {summary['set_name'].upper()}")
        print("=" * 80)
        print(f"Total Questions Evaluated:  {summary['total_questions']}")
        print(f"Overall Average Score:      {summary['overall_avg_score']} / 100.0 ({summary['overall_percentage']}%)")
        print(f"Total Execution Time:       {summary['wall_time_minutes']} min (Gate: < 15.0 min -> {'PASSED' if summary['under_15_minutes_gate'] else 'FAILED'})")
        print(f"Average Inference Speed:    {summary['avg_tokens_per_sec']} tok/s")
        print(f"Truncation Rate:            {summary.get('truncation_rate_pct', 0.0)}%")
        print(f"<|im_end|> Leaks:           {summary['im_end_leaks']}")
        print("-" * 80)

        # Comparative Table (Baseline vs Current vs Delta)
        print("\n" + "=" * 80)
        print("COMPARATIVE EVALUATION SCORECARD (BASELINE vs CURRENT)")
        print("=" * 80)
        print(f"| {'Dimension / Metric':<32} | {'Baseline':<10} | {'Current':<10} | {'Delta':<10} | {'Status':<12} |")
        print(f"|{'-'*34}|{'-'*12}|{'-'*12}|{'-'*12}|{'-'*14}|")

        base_overall = baseline.get("overall_avg_score", summary["overall_avg_score"]) if baseline else summary["overall_avg_score"]
        curr_overall = summary["overall_avg_score"]
        delta_overall = round(curr_overall - base_overall, 1)
        status_overall = "IMPROVED" if delta_overall > 0 else ("REGRESSED" if delta_overall < 0 else "BASELINE")
        print(f"| {'Overall Score (100 pts)':<32} | {base_overall:>8.1f}   | {curr_overall:>8.1f}   | {delta_overall:>+8.1f}   | {status_overall:<12} |")

        # Rubric breakdown comparison
        max_pts = {"reasoning": 25, "code": 20, "edge_cases": 15, "constraints": 15, "complexity": 10, "debugging": 10, "tradeoffs": 5}
        base_rubric = baseline.get("rubric_dimension_averages", {}) if baseline else {}
        curr_rubric = summary.get("rubric_dimension_averages", {})

        for dim, max_p in max_pts.items():
            b_val = base_rubric.get(dim, curr_rubric.get(dim, 0.0))
            c_val = curr_rubric.get(dim, 0.0)
            delta = round(c_val - b_val, 1)
            status = "IMPROVED" if delta > 0 else ("REGRESSED" if delta < 0 else "SAME")
            dim_label = f"Rubric: {dim.replace('_', ' ').title()} ({max_p}p)"
            print(f"| {dim_label:<32} | {b_val:>8.1f}   | {c_val:>8.1f}   | {delta:>+8.1f}   | {status:<12} |")

        # Category Breakdown comparison
        print("-" * 80)
        print("PER-CATEGORY BREAKDOWN:")
        print(f"| {'Category':<32} | {'Baseline %':<10} | {'Current %':<10} | {'Delta':<10} | {'Status':<12} |")
        print(f"|{'-'*34}|{'-'*12}|{'-'*12}|{'-'*12}|{'-'*14}|")

        base_cats = baseline.get("category_summary", {}) if baseline else {}
        for cat, cdata in summary["category_summary"].items():
            b_cat = base_cats.get(cat, {}).get("percentage", cdata["percentage"])
            c_cat = cdata["percentage"]
            d_cat = round(c_cat - b_cat, 1)
            s_cat = "IMPROVED" if d_cat > 0 else ("REGRESSED" if d_cat < 0 else "SAME")
            print(f"| {cat[:32]:<32} | {b_cat:>8.1f}%  | {c_cat:>8.1f}%  | {d_cat:>+8.1f}%  | {s_cat:<12} |")
        print("=" * 80 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Orbit Guardian Evaluation Harness")
    parser.add_argument("set_name", nargs="?", default="set_a", help="Evaluation set: set_a, set_b, or set_c")
    parser.add_argument("--max-questions", type=int, default=None, help="Max questions to evaluate")
    parser.add_argument("--model-path", type=str, default=None, help="Path to GGUF model")
    parser.add_argument("--max-tokens", type=int, default=500, help="Max generated tokens per question")
    args = parser.parse_args()

    harness = MasterEvalHarness(model_path=args.model_path)
    harness.run_eval(args.set_name, max_questions=args.max_questions, max_tokens_per_q=args.max_tokens)
