"""
Orbit Guardian — Continuous Learning & Interaction Harvester
------------------------------------------------------------
Captures daily conversations from test users and converts them into
high-quality, sanitized training data for continuous model improvement.

Key Protections:
1. Anti-Poisoning Filter: Discards adversarial jailbreaks, prompt injections, and profanity.
2. PII / Secret Redaction: Strips passwords, API keys, tokens, emails, phone numbers.
3. Quality Gate: Only saves complete, coherent exchanges (minimum length & structure).
4. Auto-Curated SFT Export: Formats interactions into ChatML JSONL ready for QLoRA fine-tuning.
"""

import os
import re
import json
import time
from typing import Dict, Any, Optional

FEEDBACK_DIR = os.path.join("guardian", "data", "user_feedback")
os.makedirs(FEEDBACK_DIR, exist_ok=True)
RAW_INTERACTIONS_FILE = os.path.join(FEEDBACK_DIR, "raw_interactions.jsonl")
CURATED_TRAIN_FILE = os.path.join(FEEDBACK_DIR, "continuous_learning_train.jsonl")

# Patterns for PII and sensitive token redaction
PII_PATTERNS = [
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"), "[EMAIL_REDACTED]"),
    (re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"), "[PHONE_REDACTED]"),
    (re.compile(r"(?:api[_-]?key|secret|token|password|bearer)\s*[:=]\s*['\"][A-Za-z0-9_\-]{8,}['\"]", re.IGNORECASE), "[SECRET_REDACTED]"),
    (re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"), "[CARD_REDACTED]")
]

class ContinuousLearner:
    """
    Harvests everyday user interactions, scrubs sensitive data,
    filters out attacks, and builds a continuous learning dataset.
    """

    def __init__(self):
        from guardian.guardian_runtime.conversational_guard import conversational_guard
        self.guard = conversational_guard

    def redact_pii(self, text: str) -> str:
        """Strip personal information and secrets from captured text."""
        sanitized = text
        for pattern, replacement in PII_PATTERNS:
            sanitized = pattern.sub(replacement, sanitized)
        return sanitized

    def evaluate_and_record(
        self,
        user_prompt: str,
        assistant_response: str,
        model_name: str = "Orbit-Local-Coder-0.5B",
        user_rating: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Evaluate a user exchange, scrub it, and record it if safe and high-quality.
        """
        user_clean = self.redact_pii(user_prompt.strip())
        assistant_clean = self.redact_pii(assistant_response.strip())

        # 1. Check for adversarial manipulation (Data Poisoning Prevention)
        guard_audit = self.guard.process(user_clean)
        if guard_audit["attack_detected"] or not guard_audit["safe"]:
            return {
                "recorded": False,
                "reason": f"Discarded: Adversarial manipulation attempt ({guard_audit['attack_reason']})"
            }

        # 2. Quality Gate: Ignore empty or one-character queries
        if len(user_clean) < 3 or len(assistant_clean) < 10:
            return {
                "recorded": False,
                "reason": "Discarded: Query or response too short to provide learning value."
            }

        # 3. Discard system commands or test probes
        if user_clean.startswith("{") and user_clean.endswith("}"):
            return {
                "recorded": False,
                "reason": "Discarded: JSON control probe."
            }

        entry = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": model_name,
            "intent": guard_audit["intent"],
            "user_prompt": user_clean,
            "assistant_response": assistant_clean,
            "user_rating": user_rating or "neutral"
        }

        # Save to raw interaction log
        with open(RAW_INTERACTIONS_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

        # Format into ChatML for SFT training
        sft_entry = {
            "source": "continuous_user_learning",
            "category": guard_audit["intent"],
            "messages": [
                {
                    "role": "system",
                    "content": "You are Orbit Guardian, an advanced AI software engineering and cybersecurity assistant with native conversational English mastery."
                },
                {"role": "user", "content": user_clean},
                {"role": "assistant", "content": assistant_clean}
            ]
        }

        with open(CURATED_TRAIN_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(sft_entry) + "\n")

        return {
            "recorded": True,
            "intent": guard_audit["intent"],
            "curated_path": CURATED_TRAIN_FILE
        }

# Global singleton instance
continuous_learner = ContinuousLearner()
