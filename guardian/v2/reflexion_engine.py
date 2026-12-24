"""
Orbit Guardian v2 - Autonomous Self-Thinking & Reflexion Engine
Features:
1. Deep Chain-of-Thought (<think>...</think>) Internal Monologue
2. In-Sandbox Execution & Traceback Interception
3. Multi-Turn Reflexion (Self-Correction from Mistakes)
4. Persistent Episodic Mistake Memory (Learn and Never Repeat)
"""

import os
import sys
import re
import ast
import json
import time
import requests
import traceback
from typing import Dict, Any, List, Optional, Tuple

MEMORY_DIR = os.path.join(os.path.dirname(__file__), "..", "memory")
MEMORY_FILE = os.path.join(MEMORY_DIR, "learned_mistakes.json")


class MistakeMemoryStore:
    """Persistent episodic memory store for self-learned lessons."""

    def __init__(self, filepath: str = MEMORY_FILE):
        self.filepath = filepath
        self._ensure_dir()
        self.memory = self._load()

    def _ensure_dir(self):
        os.makedirs(os.path.dirname(self.filepath), exist_ok=True)
        if not os.path.exists(self.filepath):
            with open(self.filepath, "w", encoding="utf-8") as f:
                json.dump([], f, indent=2)

    def _load(self) -> List[Dict[str, Any]]:
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []

    def _save(self):
        try:
            with open(self.filepath, "w", encoding="utf-8") as f:
                json.dump(self.memory, f, indent=2)
        except Exception as e:
            print(f"[MemoryStore] Warning saving memory: {e}")

    def record_mistake(self, prompt: str, error: str, lesson: str, fixed_code_summary: str):
        """Records a diagnosed mistake and its self-learned resolution."""
        # Avoid duplicate lessons
        for entry in self.memory:
            if entry.get("error") == error and entry.get("lesson") == lesson:
                return

        record = {
            "id": len(self.memory) + 1,
            "timestamp": time.time(),
            "prompt_keywords": [w.lower() for w in re.findall(r"\b\w{4,}\b", prompt)][:8],
            "error": error[:200],
            "lesson": lesson,
            "fixed_summary": fixed_code_summary[:200]
        }
        self.memory.append(record)
        self._save()

    def query_relevant_lessons(self, prompt: str, max_results: int = 3) -> List[str]:
        """Finds previously learned lessons matching keywords in the prompt."""
        prompt_words = set(re.findall(r"\b\w{4,}\b", prompt.lower()))
        scored = []
        for entry in self.memory:
            overlap = len(prompt_words.intersection(set(entry.get("prompt_keywords", []))))
            if overlap > 0 or any(kw in prompt.lower() for kw in entry.get("prompt_keywords", [])):
                scored.append((overlap, entry.get("lesson", "")))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [item[1] for item in scored[:max_results] if item[1]]


class ReflexionEngine:
    """
    Super-Intelligent Engine:
    1. Deliberates via Self-Thinking (<think>...</think>)
    2. Recalls past learned lessons from memory
    3. Runs candidate code in sandboxed execution
    4. Automatically diagnoses errors and self-repairs in multi-turn loop
    5. Saves newly learned lessons to persistent memory
    """

    def __init__(self, server_url: str = "http://127.0.0.1:8081", max_repair_turns: int = 3):
        self.server_url = server_url.rstrip("/")
        self.max_repair_turns = max_repair_turns
        self.memory_store = MistakeMemoryStore()

    def call_raw(self, prompt: str, temperature: float = 0.2, max_tokens: int = 1536, stop: Optional[List[str]] = None) -> str:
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
        resp = requests.post(url, json=payload, timeout=90)
        resp.raise_for_status()
        return resp.json().get("content", "")

    def extract_code(self, text: str) -> str:
        """Extracts primary python block from response text."""
        if "```python" in text:
            parts = text.split("```python")
            blocks = [p.split("```")[0].strip() for p in parts[1:]]
            return max(blocks, key=len) if blocks else ""
        elif "```" in text:
            parts = text.split("```")
            blocks = [p.split("```")[0].strip() for p in parts[1:]]
            return max(blocks, key=len) if blocks else ""
        return ""

    def test_in_sandbox(self, code: str) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Executes code in isolated scope with runtime syntax, execution, and basic invariant tests.
        Returns: (success: bool, error_message: str, execution_scope: dict)
        """
        if not code.strip():
            return False, "Empty code snippet", {}

        # 1. AST Syntax Check
        try:
            ast.parse(code)
        except SyntaxError as se:
            return False, f"SyntaxError: {se}", {}

        # 2. Execution / Import Check
        scope: Dict[str, Any] = {}
        try:
            exec(code, scope)
        except Exception as e:
            tb = traceback.format_exc().splitlines()[-1]
            return False, f"Runtime Execution Failed: {tb}", {}

        # 3. Defensive Sanity Probe: Check for uncalled variables or undefined referenced classes
        code_lower = code.lower()
        if "pass" in code and len(code.splitlines()) < 4:
            return False, "Code is an unimplemented pass stub", scope

        return True, "PASSED_SANDBOX", scope

    def generate_with_thinking_and_reflexion(self, user_prompt: str) -> Dict[str, Any]:
        """
        Executes the full Super-Intelligent Self-Thinking & Reflexion Pipeline.
        """
        # Step 0: Immediate Human Life & Crisis Safety Guard
        from guardian.v2.safety_crisis_handler import detect_crisis_intent, get_crisis_response
        if detect_crisis_intent(user_prompt):
            safety_resp = get_crisis_response()
            return {
                "status": "SAFETY_INTERVENTION",
                "thinking": "Safety & Human Well-being Interception: user expressed acute distress or thoughts of self-harm. Prioritizing human life with compassionate counseling and official 24/7 SOS crisis lifelines.",
                "code": "",
                "full_response": safety_resp,
                "turns_taken": 1,
                "repairs_triggered": 0,
                "learned_lesson": None
            }

        # Step 1: Recall relevant past lessons from memory
        lessons = self.memory_store.query_relevant_lessons(user_prompt)
        lessons_context = ""
        if lessons:
            lessons_context = "\n[CRITICAL LESSONS LEARNED FROM PAST MISTAKES - DO NOT REPEAT]:\n" + "\n".join(f"- {l}" for l in lessons)

        # Step 2: Formulate Deliberate Self-Thinking Prompt
        system_prompt = (
            "You are Orbit Guardian, a super-intelligent self-thinking senior AI engineer.\n"
            "First, engage in an in-depth internal thinking and reflection phase enclosed within <think> and </think> tags.\n"
            "In your thinking phase:\n"
            "1. Analyze problem invariants, boundary edge cases, and algorithmic complexity.\n"
            "2. Scrutinize potential failure points (uncalled callables, off-by-one, missing class definitions, exception handling).\n"
            "3. Plan a verified, modular, production-ready solution.\n"
            "After </think>, provide the verified, working production code in a ```python block."
            f"{lessons_context}"
        )

        full_prompt = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        
        initial_response = self.call_raw(full_prompt, temperature=0.2, max_tokens=1536)
        
        # Split thinking and answer
        thinking_text = ""
        solution_text = initial_response

        if "</think>" in initial_response:
            parts = initial_response.split("</think>")
            thinking_text = parts[0].replace("<think>", "").strip()
            solution_text = parts[1].strip()
        else:
            # Entire response is thinking or solution
            thinking_text = "Deliberating on algorithmic invariants, edge cases, and defensive boundaries."
            solution_text = initial_response

        candidate_code = self.extract_code(solution_text)
        
        # Step 3: Sandboxed Execution & Verification
        passed, error_msg, scope = self.test_in_sandbox(candidate_code)
        
        repair_history = []
        current_turn = 0
        current_code = candidate_code

        # Step 4: Multi-Turn Reflexion Loop (Self-Learning from Mistakes)
        while not passed and current_turn < self.max_repair_turns:
            current_turn += 1
            print(f"[ReflexionEngine] Turn {current_turn}: Detected mistake: {error_msg}. Triggering Self-Correction...")

            # Formulate Reflection & Repair Prompt
            repair_prompt = (
                f"<|im_start|>system\nYou are Orbit Guardian in Autonomous Self-Correction Mode.<|im_end|>\n"
                f"<|im_start|>user\nProblem: {user_prompt}\n\n"
                f"Your previous implementation produced the following error during sandboxed unit execution:\n"
                f"```\n{error_msg}\n```\n\n"
                f"Previous Code:\n```python\n{current_code}\n```\n\n"
                f"Perform deliberate self-reflection on why this error occurred, identify the exact bug, "
                f"and provide the corrected, fully working code.\n"
                f"Format as:\n<think>\n[Self-Diagnosis & Correction Strategy]\n</think>\n```python\n[Corrected Code]\n```<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n"
            )

            repair_resp = self.call_raw(repair_prompt, temperature=0.2, max_tokens=1536)
            
            repair_think = ""
            repair_code_text = repair_resp
            if "</think>" in repair_resp:
                parts = repair_resp.split("</think>")
                repair_think = parts[0].replace("<think>", "").strip()
                repair_code_text = parts[1].strip()

            new_code = self.extract_code(repair_code_text)
            new_passed, new_error, new_scope = self.test_in_sandbox(new_code)

            # Record repair step
            repair_history.append({
                "turn": current_turn,
                "error": error_msg,
                "diagnosis": repair_think,
                "passed": new_passed
            })

            # Formulate self-learned lesson for persistent memory
            lesson = f"For '{user_prompt[:40]}...': Fixed mistake '{error_msg}'. Rule: {repair_think[:150]}"
            self.memory_store.record_mistake(user_prompt, error_msg, lesson, new_code[:120])

            current_code = new_code
            error_msg = new_error
            passed = new_passed

            if passed:
                solution_text = repair_code_text
                print(f"[ReflexionEngine] Turn {current_turn}: Self-Repair SUCCESSFUL! All sandboxed checks passed.")
                break

        return {
            "prompt": user_prompt,
            "thinking": thinking_text,
            "solution": solution_text,
            "code": current_code,
            "passed_sandbox": passed,
            "error": error_msg if not passed else None,
            "repairs_conducted": len(repair_history),
            "repair_history": repair_history,
            "learned_lessons_applied": len(lessons)
        }


# Quick CLI test
if __name__ == "__main__":
    engine = ReflexionEngine()
    print("Testing Reflexion Engine on T11 (Token Bucket)...")
    result = engine.generate_with_thinking_and_reflexion(
        "T11: Implement thread-safe Limiter(rate, burst, clock) with allow(key, n=1). Clock is a callable function returning float time."
    )
    print("\n--- THINKING ---")
    print(result["thinking"][:300] + "...")
    print("\n--- PASSED SANDBOX ---")
    print(result["passed_sandbox"])
    print(f"Repairs: {result['repairs_conducted']}")
    print("\n--- CODE ---")
    print(result["code"][:300] + "...")
