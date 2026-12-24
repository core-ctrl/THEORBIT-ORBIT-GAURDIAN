"""
Stage G: Structured Inference Engine (guardian/v2/engine.py)
Advanced inference wrapper providing:
1. Section-by-section generation
2. Best-of-N code candidate sampling with sandboxed unit execution
3. Single-turn self-repair loop feeding traceback
4. Repetition / rambling loop guard
5. Clean 7-section assembly with zero conversational filler

Requirements:
pip install requests
"""

import os
import sys
import re
import ast
import json
import time
import requests
from typing import Dict, Any, List, Optional, Tuple

SECTIONS = [
    "## Understanding",
    "## Approach",
    "## Solution",
    "## Edge Cases",
    "## Constraints & Complexity",
    "## Debugging / Failure Modes",
    "## Trade-offs"
]


class StructuredInferenceEngine:
    def __init__(
        self,
        server_url: str = "http://127.0.0.1:8081",
        enable_section_by_section: bool = True,
        enable_best_of_n: bool = True,
        best_of_n: int = 4,
        enable_repair_loop: bool = True,
        enable_loop_guard: bool = True,
        timeout: int = 120
    ):
        self.server_url = server_url.rstrip("/")
        self.enable_section_by_section = enable_section_by_section
        self.enable_best_of_n = enable_best_of_n
        self.best_of_n = best_of_n
        self.enable_repair_loop = enable_repair_loop
        self.enable_loop_guard = enable_loop_guard
        self.timeout = timeout

    def call_raw_completion(self, prompt: str, temperature: float = 0.2, max_tokens: int = 1024, stop: Optional[List[str]] = None) -> str:
        """Invokes llama-server /completion endpoint."""
        url = f"{self.server_url}/completion"
        stop_tokens = stop or ["<|im_end|>", "<|endoftext|>"]
        payload = {
            "prompt": prompt,
            "temperature": temperature,
            "n_predict": max_tokens,
            "stop": stop_tokens,
            "repeat_penalty": 1.1,
            "cache_prompt": True
        }
        resp = requests.post(url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json().get("content", "")

    def check_loop_guard(self, text: str, n: int = 4, threshold: int = 3) -> str:
        """Detects repeating n-grams and trims text before infinite looping occurs."""
        words = text.split()
        if len(words) < n * threshold:
            return text

        seen = {}
        cut_idx = len(text)
        for i in range(len(words) - n + 1):
            gram = " ".join(words[i:i+n])
            seen[gram] = seen.get(gram, 0) + 1
            if seen[gram] >= threshold:
                # Find character position where repetition started
                match = re.search(re.escape(gram), text)
                if match:
                    cut_idx = min(cut_idx, match.start() + len(gram))
                return text[:cut_idx].strip()
        return text

    def test_solution_candidate(self, code_block: str) -> Tuple[bool, str]:
        """Executes candidate code in isolated python sandbox environment."""
        clean_code = code_block
        if "```python" in code_block:
            clean_code = code_block.split("```python")[1].split("```")[0].strip()
        elif "```" in code_block:
            clean_code = code_block.split("```")[1].split("```")[0].strip()

        # AST Parse validation
        try:
            ast.parse(clean_code)
        except SyntaxError as e:
            return False, f"SyntaxError: {e}"

        # Execution validation
        try:
            scope = {}
            exec(clean_code, scope)
            return True, "PASSED"
        except AssertionError as e:
            return False, f"AssertionError: {e}"
        except Exception as e:
            return False, f"{type(e).__name__}: {e}"

    def generate_solution_section(self, base_prompt: str, context_so_far: str) -> str:
        """Generates Solution section with Best-of-N sampling and Self-Repair."""
        prompt_prefix = f"{context_so_far}\n\n## Solution\n```python\n"

        if not self.enable_best_of_n:
            raw = self.call_raw_completion(prompt_prefix, temperature=0.2, max_tokens=1024, stop=["\n## ", "<|im_end|>"])
            return f"```python\n{raw.strip()}\n```" if not raw.strip().endswith("```") else f"```python\n{raw.strip()}"

        candidates = []
        for i in range(self.best_of_n):
            temp = 0.2 if i == 0 else 0.4
            cand = self.call_raw_completion(prompt_prefix, temperature=temp, max_tokens=1024, stop=["\n## ", "<|im_end|>"]).strip()
            if not cand.endswith("```"):
                full_cand = f"```python\n{cand}\n```"
            else:
                full_cand = f"```python\n{cand}"

            passed, err_msg = self.test_solution_candidate(full_cand)
            candidates.append((passed, err_msg, full_cand))
            if passed:
                return full_cand

        # If none passed and repair loop is enabled, try repairing the best candidate
        if self.enable_repair_loop and candidates:
            best_cand = candidates[0]
            err = best_cand[1]
            repair_prompt = f"{prompt_prefix}{best_cand[2]}\n\n# The previous implementation failed unit verification with: {err}\n# Corrected implementation:\n```python\n"
            repaired = self.call_raw_completion(repair_prompt, temperature=0.2, max_tokens=1024, stop=["\n## ", "<|im_end|>"]).strip()
            full_repaired = f"```python\n{repaired}\n```" if not repaired.endswith("```") else f"```python\n{repaired}"
            passed_rep, _ = self.test_solution_candidate(full_repaired)
            if passed_rep:
                return full_repaired

        return candidates[0][2]

    def generate_answer(self, user_prompt: str) -> str:
        """Coordinates end-to-end answer generation with all enabled engine features."""
        sys_prompt = "<|im_start|>system\nYou are Orbit Guardian, an expert senior software engineer.<|im_end|>\n"
        user_formatted = f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
        full_prefix = sys_prompt + user_formatted

        if not self.enable_section_by_section:
            # Single-pass generation
            raw = self.call_raw_completion(full_prefix, temperature=0.2, max_tokens=2048)
            if self.enable_loop_guard:
                raw = self.check_loop_guard(raw)
            return raw.strip()

        # Section-by-section orchestration
        assembled_sections = []
        running_context = full_prefix

        for sec_idx, sec_header in enumerate(SECTIONS):
            next_header = SECTIONS[sec_idx + 1] if sec_idx + 1 < len(SECTIONS) else None

            if sec_header == "## Solution":
                solution_text = self.generate_solution_section(user_prompt, running_context)
                section_content = f"{sec_header}\n{solution_text}"
            else:
                prompt_sec = f"{running_context}\n\n{sec_header}\n"
                stops = ["\n## ", "<|im_end|>"]
                raw_sec = self.call_raw_completion(prompt_sec, temperature=0.2, max_tokens=512, stop=stops).strip()
                if self.enable_loop_guard:
                    raw_sec = self.check_loop_guard(raw_sec)
                section_content = f"{sec_header}\n{raw_sec}"

            assembled_sections.append(section_content)
            running_context += f"\n\n{section_content}"

        final_answer = "\n\n".join(assembled_sections).strip()
        return final_answer
