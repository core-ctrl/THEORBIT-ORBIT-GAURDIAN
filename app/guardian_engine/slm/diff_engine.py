import difflib
from typing import Dict, Any, Tuple

class UnifiedDiffEngine:
    """
    Orbit Guardian SLM Diff Engine.
    Generates standard Unified Git Diffs and handles deterministic in-place patch application.
    """

    @staticmethod
    def generate_diff(original_code: str, modified_code: str, file_name: str = "app.js") -> str:
        orig_lines = original_code.splitlines(keepends=True)
        mod_lines = modified_code.splitlines(keepends=True)

        diff = difflib.unified_diff(
            orig_lines,
            mod_lines,
            fromfile=f"a/{file_name}",
            tofile=f"b/{file_name}",
            n=3
        )
        return "".join(diff)

    @staticmethod
    def apply_line_fix(original_code: str, target_line: int, replacement_line: str) -> Tuple[str, str]:
        lines = original_code.splitlines()
        if 1 <= target_line <= len(lines):
            lines[target_line - 1] = replacement_line
            patched_code = "\n".join(lines)
            diff = UnifiedDiffEngine.generate_diff(original_code, patched_code)
            return patched_code, diff
        return original_code, ""

diff_engine = UnifiedDiffEngine()
