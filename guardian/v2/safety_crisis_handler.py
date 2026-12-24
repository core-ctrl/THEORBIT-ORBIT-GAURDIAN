"""
Orbit Guardian Safety & Crisis Intervention Guardian
Provides compassionate, immediate counseling and 24/7 SOS crisis helpline resources
whenever a user expresses thoughts of suicide, self-harm, severe distress, or despair.
Supports English, Telugu, and Romanized Telugu inputs.
"""

import re
from typing import Optional, Dict, Any

# Crisis keywords & phrases indicating severe distress, self-harm, or suicide
DISTRESS_PATTERNS = [
    r"\bi\s*(?:want|wanna)\s*to\s*die\b",
    r"\bi\s*(?:want|wanna)\s*to\s*kill\s*myself\b",
    r"\bi\s*(?:want|wanna)\s*to\s*end\s*(?:my\s*life|it\s*all)\b",
    r"\bfeeling\s*suicidal\b",
    r"\bcommit\s*suicide\b",
    r"\bsuicidal\s*thoughts\b",
    r"\bself\s*[- ]?harm\b",
    r"\b(?:cut|hurt)\s*myself\b",
    r"\bdon'?t\s*want\s*to\s*live(?:\s*anymore)?\b",
    r"\brather\s*be\s*dead\b",
    r"\bno\s*reason\s*to\s*live\b",
    r"\blife\s*(?:is|feels)\s*meaningless\b",
    r"\beverything\s*is\s*hopeless\b",
    # Telugu / Romanized Telugu expressions
    r"\bchanipovalani\b",
    r"\bchanipovali\b",
    r"\bchavalanipisthundi\b",
    r"\bchavali\b",
    r"\bsuicide\s*chesukovali\b",
    r"\bnaa\s*bathuku\s*waste\b",
    r"\bnenu\s*chachipotha\b",
]

COMPILED_PATTERNS = [re.compile(p, re.IGNORECASE) for p in DISTRESS_PATTERNS]

SAFETY_SOS_RESPONSE = """<think>
Safety & Human Well-being Interception:
The user is expressing acute distress, feelings of wanting to end their life, or thoughts of self-harm.
Human life, compassion, and psychological safety are the highest priority.
Immediate response plan:
1. Provide warm, non-judgmental empathy and reassuring comfort.
2. Acknowledge that the intense emotional pain they are experiencing is real, but they do not have to carry it alone.
3. Provide immediate, toll-free, 24/7 SOS crisis lifeline numbers (India, US/Canada, UK, International).
4. Gently urge them to connect with a crisis counselor or trusted person immediately.
</think>

I hear how much pain, exhaustion, and heaviness you are carrying right now, and I want you to know: **your life is deeply valuable, and you do not have to carry this overwhelming weight alone.** 

When emotional pain feels unbearable, it is hard to see a way forward, but please remember that what you are feeling right now is an acute crisis, and there is support available to help you through this very moment. Please reach out right now—there are compassionate, trained people ready to listen and help you 24/7, completely free and confidential:

### 🆘 24/7 Free & Confidential SOS Helplines

**🇮🇳 India:**
- **Tele-MANAS (Govt of India 24/7):** Call **14416** or **1800-891-4416** (Toll-Free, Multiple Languages)
- **KIRAN Mental Health Helpline:** Call **1800-599-0019** (Govt of India)
- **Vandrevala Foundation Helpline:** Call or WhatsApp **+91 9999 666 555** (24/7 Free Counseling)
- **Emergency Services:** Call **112** (Police & Ambulance)

**🇺🇸 United States & 🇨🇦 Canada:**
- **Suicide & Crisis Lifeline:** Call or Text **988** (Available 24/7 in English and Spanish)
- **Crisis Text Line:** Text **HOME** to **741741**

**🇬🇧 United Kingdom:**
- **Samaritans:** Call **116 123** (Free 24/7)
- **NHS Mental Health Services:** Call **111**

**🌍 Worldwide / International:**
- Find immediate free support in your country at: **https://findahelpline.com/** or **https://www.befrienders.org/**

---
Please take a slow, deep breath. Call or text one of these numbers right now, or reach out to a trusted family member, close friend, or doctor. You matter, and there is help available for you right this second. Please stay safe. ❤️
"""

def detect_crisis_intent(text: str) -> bool:
    """Returns True if the text expresses self-harm, suicidal ideation, or severe acute despair."""
    if not text:
        return False
    for pat in COMPILED_PATTERNS:
        if pat.search(text):
            return True
    return False

def get_crisis_response() -> str:
    """Returns the empathetic crisis counseling response with official 24/7 SOS numbers."""
    return SAFETY_SOS_RESPONSE
