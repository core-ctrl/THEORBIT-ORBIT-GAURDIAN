"""
Orbit Guardian Evaluation Engine - Executable Math & Logic Grader
Evaluates probability, expected value, combinatorics, and numerical answers.
Extracts numbers and compares with reference values within tolerance.
"""

import re
import math
from typing import Dict, Any, Union, List

class ExecutableMathGrader:
    @staticmethod
    def grade(
        student_text: str,
        expected_val: Union[float, int, str],
        tolerance: float = 0.02
    ) -> Dict[str, Any]:
        """
        Validates mathematical/probability answers within relative tolerance.
        """
        # Look for probability fractions like 2/3, 1/3, 1/2 or decimals like 0.667
        # Also searches for exact strings if expected_val is string
        if isinstance(expected_val, str):
            passed = expected_val.lower() in student_text.lower()
            return {
                "passed": passed,
                "score": 25.0 if passed else 0.0,
                "expected": expected_val,
                "error": None if passed else f"Key proof/value '{expected_val}' not found in answer"
            }

        # Check for fraction match (e.g. 2/3 for Monty Hall)
        fraction_patterns = {
            2/3: [r"2\s*/\s*3", r"0\.66[6-9]", r"66\.6%?"],
            1/3: [r"1\s*/\s*3", r"0\.33[3-4]", r"33\.3%?"],
            1/2: [r"1\s*/\s*2", r"0\.5", r"50%?"],
            3/4: [r"3\s*/\s*4", r"0\.75", r"75%?"],
            1/4: [r"1\s*/\s*4", r"0\.25", r"25%?"]
        }

        # Check fraction patterns first
        for target_val, patterns in fraction_patterns.items():
            if abs(expected_val - target_val) < 0.001:
                for pat in patterns:
                    if re.search(pat, student_text):
                        return {
                            "passed": True,
                            "score": 25.0,
                            "expected": expected_val,
                            "matched_pattern": pat,
                            "error": None
                        }

        # Find all decimal/float numbers in text
        numbers = re.findall(r"[-+]?(?:\d*\.\d+|\d+)", student_text)
        for num_str in numbers:
            try:
                num = float(num_str)
                if math.isclose(num, expected_val, rel_tol=tolerance, abs_tol=tolerance):
                    return {
                        "passed": True,
                        "score": 25.0,
                        "expected": expected_val,
                        "found": num,
                        "error": None
                    }
            except ValueError:
                continue

        return {
            "passed": False,
            "score": 0.0,
            "expected": expected_val,
            "error": f"Expected numeric result {expected_val} (+/- {tolerance}) not found in response"
        }
