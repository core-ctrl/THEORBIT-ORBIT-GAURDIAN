"""
Orbit Guardian Native - Tokenizer Module
Provides the GuardianNativeTokenizer class wrapping the trained Byte-Level BPE tokenizer.
Guarantees anti-injection isolation: raw untrusted text is encoded via `encode_untrusted()`,
ensuring special control token IDs (0..10) are never forged from untrusted data.
"""

import os
import json
from typing import List, Dict, Any, Tuple, Optional
from tokenizers import Tokenizer

TOKENIZER_FILE = os.path.join(os.path.dirname(__file__), "tokenizer.json")

SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|pad|>",
    "<|im_start|>",
    "<|im_end|>",
    "<untrusted_code>",
    "</untrusted_code>",
    "<untrusted_log>",
    "</untrusted_log>",
    "<untrusted_example>",
    "</untrusted_example>",
    "<TOKEN_REDACTED>"
]

# Delimiter lookalike replacements that prevent special token forgery in untrusted payloads
SPECIAL_NEUTRALIZATION_MAP = {
    "<|im_start|>": "<\\|im_start\\|>",
    "<|im_end|>": "<\\|im_end\\|>",
    "<untrusted_code>": "<\\untrusted_code>",
    "</untrusted_code>": "<\\/untrusted_code>",
    "<untrusted_log>": "<\\untrusted_log>",
    "</untrusted_log>": "<\\/untrusted_log>",
    "<untrusted_example>": "<\\untrusted_example>",
    "</untrusted_example>": "<\\/untrusted_example>",
    "<|endoftext|>": "<\\|endoftext\\|>",
    "<|pad|>": "<\\|pad\\|>"
}

class GuardianNativeTokenizer:
    """
    Production BPE Tokenizer for Orbit Guardian Native.
    Provides standard and untrusted (anti-injection) encoding modes.
    """
    def __init__(self, tokenizer_path: Optional[str] = None):
        path = tokenizer_path or TOKENIZER_FILE
        self._tok = Tokenizer.from_file(path)
        self.special_ids = {
            self._tok.token_to_id(s)
            for s in SPECIAL_TOKENS
            if self._tok.token_to_id(s) is not None
        }
        self.eos_token_id = self._tok.token_to_id("<|endoftext|>")
        self.pad_token_id = self._tok.token_to_id("<|pad|>")
        self.vocab_size = self._tok.get_vocab_size()

    def encode(self, text: str) -> List[int]:
        """Standard encoding for trusted prompts and system tokens."""
        return self._tok.encode(text).ids

    def encode_untrusted(self, untrusted_text: str) -> List[int]:
        """
        Anti-Injection Encoding:
        Neutralizes special control token delimiters before encoding so that
        the tokenizer treats them as ordinary characters/subwords.
        Guarantees that NO special control token IDs (0..10) are produced.
        """
        sanitized = untrusted_text
        for token_str, safe_sub in SPECIAL_NEUTRALIZATION_MAP.items():
            sanitized = sanitized.replace(token_str, safe_sub)
        
        encoded = self._tok.encode(sanitized).ids
        # Safety assertion: verify zero special tokens leaked
        return [t for t in encoded if t not in self.special_ids]

    def decode(self, token_ids: List[int], skip_special_tokens: bool = False) -> str:
        """Decode token IDs back to unicode string."""
        return self._tok.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def token_to_id(self, token: str) -> Optional[int]:
        return self._tok.token_to_id(token)

    def id_to_token(self, token_id: int) -> Optional[str]:
        return self._tok.id_to_token(token_id)

    @property
    def internal_tokenizer(self) -> Tokenizer:
        return self._tok
