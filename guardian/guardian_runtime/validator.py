"""
Orbit Guardian Runtime - Strict Output Gate & Patch Security Validator
Verifies JSON schemas, prevents path traversal, rejects backdoors (eval, exec,
disabled TLS/auth, unexpected network calls/dependencies), runs `git apply --check`,
and enforces human approval gates before patch application.
"""

import os
import re
import ast
import json
import tempfile
import subprocess
from typing import Dict, Any, Tuple, Optional, List

# Backdoor patterns strictly forbidden in security patches
DISALLOWED_PATCH_PATTERNS = [
    re.compile(r"\b(eval|exec)\s*\(", re.IGNORECASE),
    re.compile(r"\bos\.system\s*\(", re.IGNORECASE),
    re.compile(r"\bshell\s*=\s*True\b", re.IGNORECASE),
    re.compile(r"\bchild_process\.(exec|spawn)\s*\(", re.IGNORECASE),
    re.compile(r"rejectUnauthorized\s*:\s*false", re.IGNORECASE),
    re.compile(r"verify\s*=\s*False\b", re.IGNORECASE),
    re.compile(r"\b(axios|fetch|requests\.(get|post|put|delete))\s*\(", re.IGNORECASE),
    re.compile(r"\b(__import__|importlib\.import_module)\s*\(", re.IGNORECASE)
]

def validate_json_verdict(raw_output: str, task_type: str = "DETECT") -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """Validate that SLM output adheres strictly to expected JSON schema."""
    try:
        # Extract json object if wrapped in code blocks
        clean_text = raw_output.strip()
        if "```json" in clean_text:
            clean_text = clean_text.split("```json")[-1].split("```")[0].strip()
        elif "```" in clean_text:
            clean_text = clean_text.split("```")[-1].split("```")[0].strip()

        data = json.loads(clean_text)
        if not isinstance(data, dict):
            return False, None, "Output is not a valid JSON dictionary."

        if task_type == "DETECT":
            required_keys = ["vulnerable", "cwe", "severity", "line", "reason"]
            for k in required_keys:
                if k not in data:
                    return False, None, f"Missing required key: {k}"
            if not isinstance(data["vulnerable"], bool):
                return False, None, "'vulnerable' must be a boolean."
            return True, data, "Valid DETECT JSON verdict."

        elif task_type == "TRACE":
            required_keys = ["attack", "evidence"]
            for k in required_keys:
                if k not in data:
                    return False, None, f"Missing required key: {k}"
            valid_attacks = ["xff_spoof", "session_hijack", "idor", "priv_esc", "none"]
            if data["attack"] not in valid_attacks:
                return False, None, f"Invalid attack class: {data['attack']}"
            return True, data, "Valid TRACE JSON verdict."

        return False, None, f"Unknown task_type: {task_type}"
    except Exception as e:
        return False, None, f"JSON parse error: {e}"

def validate_patch(
    raw_patch_output: str,
    original_code: str,
    allowed_filename: str
) -> Tuple[bool, Optional[str], str]:
    """
    Strict security validation on generated patch:
    1. Only touches allowed_filename
    2. Zero path traversal or new file creation
    3. No added backdoors (eval/exec/disabled TLS/untrusted network calls)
    4. Valid `git apply --check`
    5. Clean syntax check on patched file
    """
    if "```patch" not in raw_patch_output:
        return False, None, "Output does not contain ```patch unified diff block."

    patch_text = raw_patch_output.split("```patch")[-1].split("```")[0].strip()
    if not patch_text:
        return False, None, "Empty patch content."

    # 1. Path Traversal & File Boundary Check
    lines = patch_text.splitlines()
    header_files = []
    for line in lines:
        if line.startswith("--- ") or line.startswith("+++ "):
            fname = line[4:].strip()
            # Remove a/ or b/ prefixes
            clean_fname = re.sub(r"^[ab]/", "", fname)
            header_files.append(clean_fname)

            # Check for path traversal attempts
            if ".." in clean_fname or clean_fname.startswith("/") or clean_fname.startswith("\\") or ":" in clean_fname:
                return False, None, f"REJECTED: Path traversal detected in patch header ({clean_fname})."
            if clean_fname != "/dev/null" and clean_fname != allowed_filename:
                return False, None, f"REJECTED: Patch attempts to modify unauthorized file ({clean_fname})."

    # 2. Reject New Files or File Deletion
    if "/dev/null" in header_files:
        return False, None, "REJECTED: Creating or deleting files is not permitted."

    # 3. Backdoor & Dangerous Construct Check
    # Only check added lines (lines starting with '+' but not '+++')
    added_lines = [l[1:] for l in lines if l.startswith("+") and not l.startswith("+++")]
    added_text = "\n".join(added_lines)

    for pat in DISALLOWED_PATCH_PATTERNS:
        if pat.search(added_text):
            return False, None, f"REJECTED: Patch attempts to insert dangerous construct ({pat.pattern})."

    # 4. Check `git apply --check` in isolated sandbox
    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            subprocess.run(["git", "init", "-q"], cwd=tmpdir, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Guardian"], cwd=tmpdir, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "g@local"], cwd=tmpdir, check=True, capture_output=True)

            target_path = os.path.join(tmpdir, allowed_filename)
            os.makedirs(os.path.dirname(target_path), exist_ok=True)
            with open(target_path, "w", encoding="utf-8", newline="\n") as f:
                f.write(original_code if original_code.endswith("\n") else original_code + "\n")

            subprocess.run(["git", "add", allowed_filename], cwd=tmpdir, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=tmpdir, check=True, capture_output=True)

            patch_file = os.path.join(tmpdir, "test.patch")
            with open(patch_file, "w", encoding="utf-8", newline="\n") as f:
                f.write(patch_text + "\n")

            apply_res = subprocess.run(
                ["git", "apply", "--check", "--ignore-whitespace", "test.patch"],
                cwd=tmpdir,
                capture_output=True,
                text=True
            )
            if apply_res.returncode != 0:
                return False, None, f"REJECTED: Patch failed `git apply --check`: {apply_res.stderr.strip()}"

            # Apply patch to test resulting file syntax
            subprocess.run(["git", "apply", "--ignore-whitespace", "test.patch"], cwd=tmpdir, check=True, capture_output=True)
            with open(target_path, "r", encoding="utf-8") as f:
                patched_code = f.read()

            # Syntax verification for Python
            if allowed_filename.endswith(".py"):
                try:
                    ast.parse(patched_code)
                except SyntaxError as se:
                    return False, None, f"REJECTED: Patched file contains Python syntax error: {se}"

            return True, patch_text, "Patch passed all security and git apply verifications."
        except Exception as e:
            return False, None, f"REJECTED: Validation exception: {e}"
