"""
Query Normalizer & Colloquial Intent Preprocessor for Orbit Guardian AI.
Allows the model to understand English prompts with spelling mistakes,
phonetic typing, colloquial shorthand, and informal questions.
"""

import re
from typing import Tuple, Dict

# Dictionary of frequent phonetic/typo mappings to standard technical English
TYPO_DICTIONARY: Dict[str, str] = {
    # Common engineering typos
    r"\bbenck\s*mark\b": "benchmark",
    r"\bconitnue\b": "continue",
    r"\bvaldate\b": "validate",
    r"\bsanitiz\b": "sanitize",
    r"\bfunct\b": "function",
    r"\bfuntion\b": "function",
    r"\bfn\b": "function",
    r"\bprvt\b": "private",
    r"\bsecrity\b": "security",
    r"\bauthntication\b": "authentication",
    r"\bpasswrd\b": "password",
    r"\bdatabse\b": "database",
    r"\bvulnerablity\b": "vulnerability",
    r"\bexploit\b": "exploit",
    r"\binjectn\b": "injection",
    r"\bwebscoket\b": "websocket",
    r"\bwebsoket\b": "websocket",
    
    # Common colloquial shorthand
    r"\bwrt\b": "write",
    r"\bpls\b": "please",
    r"\bchk\b": "check",
    r"\bgenrate\b": "generate",
    r"\bwork itunayaa\b": "is it working properly",
    r"\basalu nijam a\b": "is this really genuine",
    r"\bscore enta\b": "what is the score",
}

def normalize_query_intent(raw_prompt: str) -> Tuple[str, str]:
    """
    Normalizes typos and extracts inferred intent.
    Returns:
        (normalized_prompt, contextual_hint)
    """
    cleaned = raw_prompt.strip()
    
    # Apply regex replacements for known typo patterns
    for pattern, replacement in TYPO_DICTIONARY.items():
        cleaned = re.sub(pattern, replacement, cleaned, flags=re.IGNORECASE)
    
    # Infer conversational intent if question is colloquial
    context_hint = ""
    lower = raw_prompt.lower()
    if any(k in lower for k in ["benck mark", "benchmark", "score", "marks", "grade"]):
        context_hint = "User is requesting benchmark verification, performance metrics, or scores."
    elif any(k in lower for k in ["write", "code", "python", "function", "sanitize"]):
        context_hint = "User is requesting code synthesis or security validation implementation."
    elif any(k in lower for k in ["secure", "attack", "vulnerability", "cwe", "sqli"]):
        context_hint = "User is asking about security vulnerability auditing or defense."
        
    return cleaned, context_hint

def build_robust_system_prompt() -> str:
    """
    Returns an aligned system prompt that equips the model with
    native natural language tolerance for spelling mistakes and informal queries.
    """
    return (
        "You are Orbit Guardian, an advanced cybersecurity and software engineering AI. "
        "You have native English comprehension and deep linguistic flexibility. "
        "Even if the user makes spelling mistakes, uses informal abbreviations, or enters typos, "
        "intelligently understand their core intent and answer with clear, structured, and helpful English explanations. "
        "Provide direct technical answers and production-quality code."
    )
