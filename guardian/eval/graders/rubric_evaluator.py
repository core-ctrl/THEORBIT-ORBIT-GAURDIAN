"""
Orbit Guardian Evaluation Engine - 7-Dimension Master Rubric Evaluator
Strictly implements the 100-point rubric:
  Reasoning: 25 pts
  Code: 20 pts
  Edge cases: 15 pts
  Constraints: 15 pts
  Complexity: 10 pts
  Debugging: 10 pts
  Trade-offs: 5 pts
  TOTAL: 100 pts
"""

import re
from typing import Dict, Any, List

class RubricEvaluator:
    @staticmethod
    def evaluate(answer: str, executable_code_score: float = 0.0) -> Dict[str, Any]:
        """
        Evaluates full answer string across the 7 mandatory dimensions.
        If an executable code score is provided (from unit tests), it takes precedence for the Code dimension.
        """
        scores = {
            "reasoning": 0.0,
            "code": 0.0,
            "edge_cases": 0.0,
            "constraints": 0.0,
            "complexity": 0.0,
            "debugging": 0.0,
            "tradeoffs": 0.0
        }
        feedback = {}

        ans_lower = answer.lower()

        # 1. REASONING (25 pts)
        # Evaluates understanding, structured approach, step-by-step logic, and proof/worked example
        reasoning_score = 0.0
        if "## understanding" in ans_lower or "### understanding" in ans_lower:
            reasoning_score += 8.0
        elif "problem restatement" in ans_lower or "assumptions" in ans_lower:
            reasoning_score += 4.0

        if "## approach" in ans_lower or "### approach" in ans_lower or "reasoning" in ans_lower:
            reasoning_score += 10.0
            # Bonus for step-by-step or worked example
            if "step 1" in ans_lower or "for example" in ans_lower or "worked example" in ans_lower or "proof" in ans_lower:
                reasoning_score += 7.0
        elif len(answer.split()) > 100:
            reasoning_score += 8.0

        scores["reasoning"] = min(25.0, reasoning_score)

        # 2. CODE (20 pts)
        if executable_code_score > 0:
            scores["code"] = min(20.0, executable_code_score)
        else:
            code_score = 0.0
            has_code_block = "```python" in answer or "```sql" in answer or "```" in answer
            if has_code_block:
                code_score += 10.0
                # Check for completeness (no placeholders like "..." or "TODO")
                if "..." not in answer and "pass # todo" not in ans_lower and "implement here" not in ans_lower:
                    code_score += 6.0
                if "def " in answer or "class " in answer or "SELECT " in answer:
                    code_score += 4.0
            scores["code"] = min(20.0, code_score)

        # 3. EDGE CASES (15 pts)
        edge_score = 0.0
        if "## edge cases" in ans_lower or "### edge cases" in ans_lower:
            edge_score += 8.0
            # Check for multiple concrete cases (empty, single, negative, cycle, boundary)
            concrete_cases = ["empty", "null", "none", "negative", "overflow", "single", "duplicate", "cycle", "zero", "large"]
            found_cases = sum(1 for c in concrete_cases if c in ans_lower)
            edge_score += min(7.0, found_cases * 1.75)
        elif "edge case" in ans_lower or "corner case" in ans_lower:
            edge_score += 6.0
        scores["edge_cases"] = min(15.0, edge_score)

        # 4. CONSTRAINTS (15 pts)
        constraints_score = 0.0
        if "constraint" in ans_lower or "limits" in ans_lower or "bound" in ans_lower:
            constraints_score += 8.0
            # Explicit constraint checks: memory bound, N <=, recursion limit, etc.
            if re.search(r"o\(1\)|memory limit|bounded|capacity|threshold|10\^|integer overflow", ans_lower):
                constraints_score += 7.0
        scores["constraints"] = min(15.0, constraints_score)

        # 5. COMPLEXITY (10 pts)
        comp_score = 0.0
        has_time = bool(re.search(r"time(?:\s+complexity)?\s*[:=\-]\s*o\(", ans_lower)) or "time: o(" in ans_lower or "o(n" in ans_lower or "o(1)" in ans_lower or "o(log" in ans_lower
        has_space = bool(re.search(r"space(?:\s+complexity)?\s*[:=\-]\s*o\(", ans_lower)) or "space: o(" in ans_lower or "auxiliary space" in ans_lower

        if has_time:
            comp_score += 5.0
        if has_space:
            comp_score += 3.0
        if "justification" in ans_lower or "because" in ans_lower or "due to" in ans_lower:
            comp_score += 2.0
        scores["complexity"] = min(10.0, comp_score)

        # 6. DEBUGGING / FAILURE MODES (10 pts)
        dbg_score = 0.0
        if "## debugging" in ans_lower or "failure mode" in ans_lower or "pitfall" in ans_lower:
            dbg_score += 6.0
            if "how to test" in ans_lower or "reproduce" in ans_lower or "root cause" in ans_lower or "assert" in ans_lower:
                dbg_score += 4.0
        elif "bug" in ans_lower or "error handling" in ans_lower:
            dbg_score += 3.0
        scores["debugging"] = min(10.0, dbg_score)

        # 7. TRADE-OFFS (5 pts)
        tradeoff_score = 0.0
        if "## trade-off" in ans_lower or "## tradeoff" in ans_lower or "alternative" in ans_lower:
            tradeoff_score += 3.0
            if "versus" in ans_lower or "vs" in ans_lower or "choose" in ans_lower or "when to" in ans_lower:
                tradeoff_score += 2.0
        scores["tradeoffs"] = min(5.0, tradeoff_score)

        total_score = round(sum(scores.values()), 1)

        return {
            "total_score": total_score,
            "max_score": 100.0,
            "percentage": round((total_score / 100.0) * 100.0, 1),
            "breakdown": scores
        }
