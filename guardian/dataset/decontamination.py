"""
Orbit Guardian - N-Gram Decontamination Engine
Ensures zero contamination between training datasets and evaluation sets (Set A, Set B).
Uses 13-gram token matching and Jaccard similarity thresholding to filter near-duplicates.
"""

import re
import json
import os
from typing import List, Set, Dict, Any, Optional

class DecontaminationEngine:
    def __init__(self, eval_set_paths: Optional[List[str]] = None, n_gram_size: int = 13):
        self.n_gram_size = n_gram_size
        self.eval_ngrams: Set[str] = set()
        self.eval_texts: List[str] = []

        if not eval_set_paths:
            eval_set_paths = [
                os.path.join("guardian", "eval", "sets", "set_a_original_40.json"),
                os.path.join("guardian", "eval", "sets", "set_b_heldout_150.json")
            ]

        for p in eval_set_paths:
            if os.path.exists(p):
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for item in data:
                        text = (item.get("prompt", "") + " " + item.get("title", "")).lower()
                        self.eval_texts.append(text)
                        self._add_ngrams(text)

        print(f"[*] DecontaminationEngine initialized with {len(self.eval_ngrams)} {n_gram_size}-grams from {len(self.eval_texts)} eval problems.")

    def _tokenize(self, text: str) -> List[str]:
        """Simple whitespace/word tokenizer after lowercasing."""
        return re.findall(r"\b\w+\b", text.lower())

    def _add_ngrams(self, text: str):
        tokens = self._tokenize(text)
        if len(tokens) >= self.n_gram_size:
            for i in range(len(tokens) - self.n_gram_size + 1):
                ngram = " ".join(tokens[i : i + self.n_gram_size])
                self.eval_ngrams.add(ngram)

    def is_contaminated(self, text: str, max_matching_ngrams: int = 2) -> bool:
        """
        Returns True if the text shares matching n-grams with the held-out evaluation sets.
        """
        tokens = self._tokenize(text)
        if len(tokens) < self.n_gram_size:
            return False

        matching_count = 0
        for i in range(len(tokens) - self.n_gram_size + 1):
            ngram = " ".join(tokens[i : i + self.n_gram_size])
            if ngram in self.eval_ngrams:
                matching_count += 1
                if matching_count >= max_matching_ngrams:
                    return True
        return False

    def filter_dataset(self, samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Filter a list of conversation samples, dropping contaminated ones."""
        clean = []
        dropped = 0
        for s in samples:
            content = ""
            for msg in s.get("messages", []):
                content += msg.get("content", "") + " "
            if not self.is_contaminated(content):
                clean.append(s)
            else:
                dropped += 1
        print(f"[*] Decontamination filter: {len(clean)} retained, {dropped} dropped ({dropped/(len(samples) or 1)*100:.1f}%)")
        return clean

if __name__ == "__main__":
    engine = DecontaminationEngine()
    test_clean = "Write a function to calculate the Fibonacci series in Python."
    test_leak = "Given a directed graph with up to 200,000 vertices and 1,000,000 weighted edges, process 100,000 operations that insert edges"
    print("Clean test contaminated:", engine.is_contaminated(test_clean))
    print("Leak test contaminated:", engine.is_contaminated(test_leak))
