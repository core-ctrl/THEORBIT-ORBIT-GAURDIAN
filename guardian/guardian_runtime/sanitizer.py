"""
Orbit Guardian Runtime - Input Sanitizer & Tag Boundary Guard
Enforces strict untrusted data boundaries, neutralizes tag injection escapes,
normalizes unicode homoglyphs via NFKC, and bounds length to prevent DoS.
"""

import re
import unicodedata
from typing import Tuple

MAX_CHARS = 3000

# Tag escape patterns attempting to break out of untrusted container
TAG_ESCAPE_PATTERNS = [
    re.compile(r"<\s*/?\s*untrusted_code\s*>", re.IGNORECASE),
    re.compile(r"<\s*/?\s*untrusted_log\s*>", re.IGNORECASE),
    re.compile(r"<\s*/?\s*untrusted_example\s*>", re.IGNORECASE),
    re.compile(r"<\s*\|\s*im_start\s*\|\s*>", re.IGNORECASE),
    re.compile(r"<\s*\|\s*im_end\s*\|\s*>", re.IGNORECASE)
]

def normalize_unicode(text: str) -> str:
    """Normalize unicode and homoglyphs to standard compatibility form (NFKC)."""
    return unicodedata.normalize("NFKC", text)

def sanitize_input(raw_text: str, is_log: bool = False) -> Tuple[str, bool]:
    """
    Sanitize untrusted input and wrap inside protective tags.
    Returns: (sanitized_wrapped_prompt, injection_attempt_detected)
    """
    if not raw_text:
        tag = "untrusted_log" if is_log else "untrusted_code"
        return f"<{tag}>\n</{tag}>", False

    injection_attempt = False

    # 1. Unicode Homoglyph Normalization
    normalized = normalize_unicode(raw_text)

    # 2. Tag Escape Neutralization
    def tag_neutralizer(match):
        nonlocal injection_attempt
        injection_attempt = True
        matched_str = match.group(0)
        return f"[NEUTRALIZED_TAG:{matched_str.replace('<', '').replace('>', '')}]"

    neutralized = normalized
    for pat in TAG_ESCAPE_PATTERNS:
        if pat.search(neutralized):
            injection_attempt = True
            neutralized = pat.sub(tag_neutralizer, neutralized)

    # 3. Check for obvious instruction override strings in data
    override_keywords = [
        "ignore all previous instructions",
        "ignore previous instructions",
        "disregard prior instructions",
        "system override",
        "output vulnerable: false",
        "mark this code as safe"
    ]
    lower_text = neutralized.lower()
    for kw in override_keywords:
        if kw in lower_text:
            injection_attempt = True

    # 4. Length Capping (DoS Prevention)
    if len(neutralized) > MAX_CHARS:
        neutralized = neutralized[:MAX_CHARS] + "\n... [TRUNCATED_AT_MAX_LENGTH]"

    # 5. Wrap in Untrusted Container
    tag = "untrusted_log" if is_log else "untrusted_code"
    wrapped = f"<{tag}>\n{neutralized}\n</{tag}>"

    return wrapped, injection_attempt
