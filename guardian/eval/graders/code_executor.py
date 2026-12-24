"""
Orbit Guardian Evaluation Engine - Executable Code Grader
Executes Python solution strings against automated unit test suites in an isolated sandbox.
Times out after 5.0 seconds to prevent infinite loops.
"""

import sys
import io
import time
import traceback
import multiprocessing
from typing import Dict, Any, List, Optional

def _run_with_tests(code_str: str, test_suite_str: str, result_queue: multiprocessing.Queue):
    """Worker process that executes candidate code followed by test suite assertions."""
    stdout_capture = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = stdout_capture
    success = False
    error_msg = ""

    try:
        scope = {}
        # Execute solution code
        exec(code_str, scope, scope)
        # Execute assertions and unit tests
        exec(test_suite_str, scope, scope)
        success = True
    except AssertionError as ae:
        success = False
        error_msg = f"AssertionFailed: {str(ae) or 'test condition violated'}"
    except Exception as e:
        success = False
        error_msg = f"{type(e).__name__}: {str(e)}"
    finally:
        sys.stdout = old_stdout

    result_queue.put({
        "passed": success,
        "error": error_msg,
        "stdout": stdout_capture.getvalue()[:1000]
    })

class ExecutableCodeGrader:
    @staticmethod
    def grade(code_str: str, test_suite_str: str, timeout: float = 4.0) -> Dict[str, Any]:
        """
        Runs code_str against test_suite_str with hard execution timeout.
        """
        if not code_str or not code_str.strip():
            return {"passed": False, "score": 0.0, "error": "Empty code output", "runtime_ms": 0.0}

        # Extract code from markdown block if formatted
        if "```python" in code_str:
            parts = code_str.split("```python")
            code_str = parts[1].split("```")[0]
        elif "```" in code_str:
            parts = code_str.split("```")
            code_str = parts[1]

        q = multiprocessing.Queue()
        p = multiprocessing.Process(target=_run_with_tests, args=(code_str, test_suite_str, q))

        t0 = time.perf_counter()
        p.start()
        p.join(timeout=timeout)
        runtime_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        if p.is_alive():
            p.terminate()
            p.join(timeout=1.0)
            return {
                "passed": False,
                "score": 0.0,
                "error": f"TimeoutExpired (> {timeout}s)",
                "runtime_ms": runtime_ms
            }

        if not q.empty():
            res = q.get()
            return {
                "passed": res["passed"],
                "score": 20.0 if res["passed"] else 0.0, # 20 points for working code
                "error": res["error"],
                "runtime_ms": runtime_ms,
                "stdout": res["stdout"]
            }

        return {
            "passed": False,
            "score": 0.0,
            "error": "Process crashed or terminated abnormally",
            "runtime_ms": runtime_ms
        }
