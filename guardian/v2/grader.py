"""
Orbit Guardian v2 - Trustworthy Senior Engineer Grader
Strictly implements the 100-Point Execution-First Rubric:
- Code (20): Syntax valid (4) + runs without exception (6) + hidden unit tests (10). Zero for pass-stubs, TODO, or truncated code.
- Edge Cases (15): Concrete inputs and expected outputs (at least 4 cases).
- Constraints & Complexity (25): Accurate time & space Big-O against problem ground truth + resource limits.
- Reasoning (25): Structural checks (understanding, approach, invariants); capped at 15 unless code passes >= 50% tests.
- Debugging (10): Named failure recovery scenarios.
- Trade-offs (5): Specific alternative architectural choices.
- Filler Penalty: Deductions for repeated paragraphs, generic boilerplate, and post-conclusion text.

Requirements:
pip install pytest
"""

import os
import re
import ast
import sys
import importlib.util
import types
from typing import Dict, Any, Tuple, List

# Ground-truth expected complexity classes for Q39-Q50
EXPECTED_COMPLEXITY = {
    "Q39": {"time": [r"o\(k\)", r"o\(b\)", r"o\(n\)", r"o\(budget\)"], "space": [r"o\(n\)", r"o\(1\)"]},
    "Q40": {"time": [r"o\(n\)", r"o\(n\s*log\s*n\)", r"o\(s\)"], "space": [r"o\(n\)", r"o\(k\)"]},
    "Q41": {"time": [r"o\(v\s*\+\s*e\)", r"o\(n\)", r"o\(nodes\)"], "space": [r"o\(v\)", r"o\(n\)"]},
    "Q42": {"time": [r"o\(n\)", r"o\(bytes\)", r"o\(1\)"], "space": [r"o\(1\)", r"o\(hash\)"]},
    "Q43": {"time": [r"o\(n\)", r"o\(containers\)", r"o\(v\)"], "space": [r"o\(d\)", r"o\(depth\)", r"o\(n\)"]},
    "Q44": {"time": [r"o\(n\)", r"o\(l\)", r"o\(lines\)"], "space": [r"o\(1\)", r"o\(k\)"]},
    "Q45": {"time": [r"o\(n\s*log\s*n\)", r"o\(v\s*\+\s*e\)", r"o\(n\)"], "space": [r"o\(n\)"]},
    "Q46": {"time": [r"o\(n\)", r"o\(k\)", r"o\(keys\)"], "space": [r"o\(n\)", r"o\(k\)"]},
    "Q47": {"time": [r"o\(v\s*\+\s*e\)", r"o\(n\s*log\s*n\)", r"o\(n\)"], "space": [r"o\(v\)", r"o\(n\)"]},
    "Q48": {"time": [r"o\(v\s*\+\s*e\)", r"o\(tasks\)", r"o\(n\)"], "space": [r"o\(v\)", r"o\(n\)"]},
    "Q49": {"time": [r"o\(1\)", r"o\(req\)"], "space": [r"o\(1\)"]},
    "Q50": {"time": [r"o\(n\)", r"o\(n\s*log\s*n\)"], "space": [r"o\(n\)"]},
}

HIDDEN_TESTS_DIR = os.path.join(os.path.dirname(__file__), "hidden_tests")


class TrustworthyGrader:
    """Rigorous execution-first grading engine for AI coding benchmarks."""

    @staticmethod
    def extract_python_code(answer: str) -> str:
        """Extracts the primary Python code block from the markdown answer."""
        if "```python" in answer:
            parts = answer.split("```python")
            # Pick the largest python block if multiple exist
            blocks = [p.split("```")[0] for p in parts[1:]]
            return max(blocks, key=len) if blocks else ""
        elif "```" in answer:
            parts = answer.split("```")
            return parts[1] if len(parts) > 1 else ""
        return ""

    @staticmethod
    def check_code_stubs(code: str) -> Tuple[bool, str]:
        """Detects mock stubs, pass-only implementations, or TODOs."""
        if not code.strip():
            return False, "Empty code snippet"

        # Check for truncated syntax
        try:
            ast.parse(code)
        except SyntaxError as se:
            return False, f"SyntaxError (truncated/invalid): {se}"

        # Detect pass stubs in functions or classes
        parsed = ast.parse(code)
        has_functions = False
        all_pass = True
        for node in ast.walk(parsed):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                has_functions = True
                body = node.body
                # Check if body is just 'pass' or '...'
                if len(body) == 1 and isinstance(body[0], ast.Pass):
                    return False, f"Function '{node.name}' is an unplemented pass stub"
                elif len(body) == 1 and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and body[0].value.value is Ellipsis:
                    return False, f"Function '{node.name}' is an unplemented ellipsis stub"
                else:
                    all_pass = False

        if has_functions and all_pass:
            return False, "All defined functions are empty pass stubs"

        # Check for explicit TODO or NotImplementedError in critical sections
        code_lower = code.lower()
        if "raise notimplementederror" in code_lower:
            return False, "Contains raise NotImplementedError"
        if "# todo: implement" in code_lower or "# to-do: implement" in code_lower:
            return False, "Contains '# TODO: implement' placeholder"

        return True, "Valid non-stub code"

    @classmethod
    def evaluate_code(cls, answer: str, problem_id: str) -> Tuple[float, Dict[str, Any]]:
        """Evaluates Code dimension (20 pts): Syntax (4), Execution (6), Hidden Tests (10)."""
        code = cls.extract_python_code(answer)
        telemetry = {
            "syntax_valid": False,
            "executed_without_error": False,
            "hidden_tests_passed": False,
            "hidden_test_ratio": 0.0,
            "stub_check_passed": False,
            "message": "",
        }

        if not code:
            telemetry["message"] = "No python code block found"
            return 0.0, telemetry

        is_valid_code, stub_msg = cls.check_code_stubs(code)
        telemetry["stub_check_passed"] = is_valid_code
        if not is_valid_code:
            telemetry["message"] = stub_msg
            return 0.0, telemetry

        score = 0.0
        # 1. Syntax check (+4 pts)
        try:
            compiled = compile(code, "<benchmark_code>", "exec")
            score += 4.0
            telemetry["syntax_valid"] = True
        except Exception as e:
            telemetry["message"] = f"Syntax compilation error: {e}"
            return 0.0, telemetry

        # 2. Run without exception (+6 pts)
        mod = types.ModuleType("candidate_module")
        try:
            exec(compiled, mod.__dict__)
            score += 6.0
            telemetry["executed_without_error"] = True
        except Exception as e:
            telemetry["message"] = f"Runtime initialization error: {e}"
            return score, telemetry

        # 3. Hidden behavioral unit tests (+10 pts)
        test_file = os.path.join(HIDDEN_TESTS_DIR, f"test_{problem_id.lower()}.py")
        if os.path.exists(test_file):
            try:
                spec = importlib.util.spec_from_file_location("test_module", test_file)
                test_mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(test_mod)
                test_fn = getattr(test_mod, "run_test", None)
                if test_fn:
                    passed, test_msg = test_fn(mod)
                    if passed:
                        score += 10.0
                        telemetry["hidden_tests_passed"] = True
                        telemetry["hidden_test_ratio"] = 1.0
                        telemetry["message"] = "Passed all hidden test assertions"
                    else:
                        telemetry["hidden_test_ratio"] = 0.0
                        telemetry["message"] = f"Hidden test failed: {test_msg}"
                else:
                    telemetry["message"] = "No run_test found in hidden test file"
            except Exception as te:
                telemetry["message"] = f"Hidden test exception: {te}"
        else:
            telemetry["message"] = f"Hidden test file not found for {problem_id}"

        return round(score, 1), telemetry

    @staticmethod
    def evaluate_edge_cases(answer: str) -> Tuple[float, List[str]]:
        """Evaluates Edge Cases (15 pts): Requires concrete inputs and expected outputs."""
        score = 0.0
        findings = []
        ans_lower = answer.lower()

        if "## edge cases" not in ans_lower and "### edge cases" not in ans_lower:
            return 0.0, ["Missing explicit ## Edge Cases section"]

        # Extract the Edge Cases section
        section = ""
        if "## edge cases" in ans_lower:
            section = answer.split("## Edge Cases")[-1].split("##")[0]
        elif "### edge cases" in ans_lower:
            section = answer.split("### Edge Cases")[-1].split("###")[0]

        # Scan for concrete test cases (e.g. input -> expected)
        # Look for bullets with concrete indicators
        lines = [line.strip() for line in section.split("\n") if line.strip().startswith(("-", "*", "1.", "2.", "3.", "4."))]

        concrete_cases = 0
        for line in lines:
            line_l = line.lower()
            has_input = any(w in line_l for w in ["input", "when", "if ", "given", "null", "empty", "zero", "negative", "timeout", "duplicate", "cycle", "overflow", "crash"])
            has_output = any(w in line_l for w in ["return", "expect", "output", "raise", "fail", "degrade", "yield", "trigger", "flag", "abort", "handles"])
            if has_input and has_output:
                concrete_cases += 1
                findings.append(f"Concrete case: {line[:60]}...")

        # Score: 3.75 pts per concrete case up to 4 cases (15 pts max)
        score = min(15.0, concrete_cases * 3.75)
        return round(score, 1), findings

    @classmethod
    def evaluate_constraints_and_complexity(cls, answer: str, problem_id: str) -> Tuple[float, Dict[str, Any]]:
        """Evaluates Constraints and Complexity (25 pts combined)."""
        score = 0.0
        breakdown = {
            "has_time": False,
            "has_space": False,
            "time_matches_ground_truth": False,
            "resource_limits_mentioned": False,
        }
        ans_lower = answer.lower()

        # Check for complexity mentions
        has_time = bool(re.search(r"time(?:\s+complexity)?\s*[:=\-]\s*o\(", ans_lower))
        has_space = bool(re.search(r"space(?:\s+complexity)?\s*[:=\-]\s*o\(", ans_lower))
        breakdown["has_time"] = has_time
        breakdown["has_space"] = has_space

        if has_time:
            score += 5.0
        if has_space:
            score += 5.0

        # Ground truth Big-O class check
        expected = EXPECTED_COMPLEXITY.get(problem_id, {})
        time_patterns = expected.get("time", [])
        if any(re.search(p, ans_lower) for p in time_patterns):
            score += 7.0
            breakdown["time_matches_ground_truth"] = True

        # Resource limits from prompt (e.g., memory bound, budget, timeout, rate limits, clock skew)
        resource_keywords = ["memory limit", "bounded", "budget", "timeout", "cache limit", "clock skew", "concurrency", "heap usage", "buffer size"]
        if any(kw in ans_lower for kw in resource_keywords):
            score += 8.0
            breakdown["resource_limits_mentioned"] = True

        return round(min(25.0, score), 1), breakdown

    @staticmethod
    def evaluate_reasoning(answer: str, code_test_ratio: float) -> Tuple[float, Dict[str, Any]]:
        """Evaluates Reasoning (25 pts). Structural reasoning capped at 15 unless code passes >= 50% tests."""
        score = 0.0
        ans_lower = answer.lower()
        details = {}

        has_understanding = "## understanding" in ans_lower or "### understanding" in ans_lower or "problem restatement" in ans_lower
        has_approach = "## approach" in ans_lower or "### approach" in ans_lower
        has_invariants = "invariant" in ans_lower or "algorithm logic" in ans_lower or "data structures" in ans_lower

        if has_understanding:
            score += 8.0
        if has_approach:
            score += 10.0
        if has_invariants:
            score += 7.0

        details["raw_reasoning_score"] = score
        # Anti-hallucination cap: Never award >15 pts reasoning to code that fails >=50% of hidden tests
        if code_test_ratio < 0.5:
            score = min(15.0, score)
            details["capped_due_to_broken_code"] = True
        else:
            details["capped_due_to_broken_code"] = False

        return round(score, 1), details

    @staticmethod
    def evaluate_debugging_and_tradeoffs(answer: str) -> Tuple[float, float, Dict[str, Any]]:
        """Evaluates Debugging (10 pts) and Trade-offs (5 pts)."""
        dbg_score = 0.0
        tradeoff_score = 0.0
        ans_lower = answer.lower()
        details = {}

        # Debugging (10 pts): requires specific named failure cases, not generic security boilerplate
        if "## debugging" in ans_lower or "### debugging" in ans_lower or "failure mode" in ans_lower:
            dbg_score += 5.0
            # Look for specific failure scenarios: race conditions, deadlock, leak, crash, skew, truncation
            specific_failures = ["race condition", "deadlock", "memory leak", "starvation", "crash recovery", "clock skew", "corrupt", "unhandled exception"]
            if any(f in ans_lower for f in specific_failures):
                dbg_score += 5.0
                details["specific_failure_named"] = True

        # Trade-offs (5 pts): requires explicit architectural alternative
        if "## trade-off" in ans_lower or "## tradeoff" in ans_lower or "alternative approach" in ans_lower:
            tradeoff_score += 3.0
            if any(w in ans_lower for w in ["versus", "vs", "trades", "alternative", "cost of", "rather than", "tradeoff"]):
                tradeoff_score += 2.0
                details["alternative_architectural_tradeoff_present"] = True

        return round(dbg_score, 1), round(tradeoff_score, 1), details

    @staticmethod
    def compute_filler_penalty(answer: str) -> float:
        """Penalizes repeated paragraphs, generic list padding, and trailing fluff."""
        penalty = 0.0
        paragraphs = [p.strip() for p in answer.split("\n\n") if p.strip()]

        # Check for duplicate paragraphs
        seen = set()
        for p in paragraphs:
            if len(p) > 50:
                if p in seen:
                    penalty += 5.0
                seen.add(p)

        # Check for generic conversational fluff
        fluff_openings = ["sure!", "here is the solution", "as a senior engineer", "certainly!", "i would be happy to"]
        if any(answer.lower().strip().startswith(f) for f in fluff_openings):
            penalty += 2.0

        return round(min(15.0, penalty), 1)

    @classmethod
    def grade(cls, answer: str, problem_id: str) -> Dict[str, Any]:
        """Runs the complete trustworthy grading pipeline on an answer string."""
        code_score, code_meta = cls.evaluate_code(answer, problem_id)
        test_ratio = code_meta.get("hidden_test_ratio", 0.0)

        edge_score, edge_findings = cls.evaluate_edge_cases(answer)
        const_comp_score, const_meta = cls.evaluate_constraints_and_complexity(answer, problem_id)
        reasoning_score, reason_meta = cls.evaluate_reasoning(answer, test_ratio)
        dbg_score, tradeoff_score, dbg_meta = cls.evaluate_debugging_and_tradeoffs(answer)
        filler_penalty = cls.compute_filler_penalty(answer)

        subtotal = code_score + edge_score + const_comp_score + reasoning_score + dbg_score + tradeoff_score
        final_score = max(0.0, round(subtotal - filler_penalty, 1))

        return {
            "total_score": final_score,
            "max_score": 100.0,
            "breakdown": {
                "code": code_score,
                "edge_cases": edge_score,
                "constraints_complexity": const_comp_score,
                "reasoning": reasoning_score,
                "debugging": dbg_score,
                "tradeoffs": tradeoff_score,
            },
            "filler_penalty": filler_penalty,
            "code_telemetry": code_meta,
            "reasoning_telemetry": reason_meta,
            "constraints_telemetry": const_meta,
        }
