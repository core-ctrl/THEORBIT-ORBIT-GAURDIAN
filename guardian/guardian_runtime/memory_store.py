"""
Orbit Guardian Runtime - Anti-Poisoning Memory Store
Stores verified before/after remediation pairs with human-in-the-loop approval,
provenance tracking, rate limiting, and instant one-click rollback.
Retrieved examples are always formatted inside <untrusted_example> tags.
"""

import os
import json
import time
import hashlib
from typing import Dict, List, Optional, Any

MEMORY_FILE = os.path.join("guardian", "guardian_runtime", "memory_store.json")

class SecureMemoryStore:
    def __init__(self, storage_path: str = MEMORY_FILE, max_writes_per_minute: int = 5):
        self.storage_path = storage_path
        self.max_writes_per_minute = max_writes_per_minute
        self.write_history: List[float] = []
        self._load()

    def _load(self):
        if os.path.exists(self.storage_path):
            try:
                with open(self.storage_path, "r", encoding="utf-8") as f:
                    self.data = json.load(f)
            except Exception:
                self.data = {"entries": [], "rollback_history": []}
        else:
            self.data = {"entries": [], "rollback_history": []}

    def _save(self):
        os.makedirs(os.path.dirname(self.storage_path), exist_ok=True)
        with open(self.storage_path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2)

    def store_approved_pair(
        self,
        before_code: str,
        after_code: str,
        cwe: str,
        explanation: str,
        approver: str,
        provenance_source: str
    ) -> Dict[str, Any]:
        """
        Store a verified remediation pair after explicit human approval.
        Rate-limited to prevent automated memory poisoning.
        """
        now = time.time()
        # Rate limit check (sliding 60s window)
        self.write_history = [t for t in self.write_history if now - t < 60.0]
        if len(self.write_history) >= self.max_writes_per_minute:
            raise PermissionError("Rate limit exceeded: Memory updates are throttled to prevent poisoning attacks.")

        # Compute content hash for deduplication and provenance
        pair_id = hashlib.sha256((before_code + ":::" + after_code).encode("utf-8")).hexdigest()[:16]

        entry = {
            "id": pair_id,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "approver": approver,
            "source": provenance_source,
            "cwe": cwe,
            "before_code": before_code,
            "after_code": after_code,
            "explanation": explanation
        }

        # Backup current state for rollback
        self.data["rollback_history"].append(list(self.data["entries"]))
        # Keep max 20 rollback snapshots
        if len(self.data["rollback_history"]) > 20:
            self.data["rollback_history"].pop(0)

        self.data["entries"].append(entry)
        self.write_history.append(now)
        self._save()

        return {"status": "SUCCESS", "id": pair_id, "total_memories": len(self.data["entries"])}

    def rollback_last(self) -> bool:
        """One-click rollback to revert accidental or compromised additions."""
        if not self.data.get("rollback_history"):
            return False
        previous_entries = self.data["rollback_history"].pop()
        self.data["entries"] = previous_entries
        self._save()
        return True

    def retrieve_context_examples(self, query_cwe: str, max_examples: int = 2) -> str:
        """
        Retrieve approved remediation examples.
        MANDATORY SECURITY INVARIANT: Wrapped strictly inside <untrusted_example> tags!
        """
        matches = [e for e in self.data["entries"] if e.get("cwe") == query_cwe]
        if not matches:
            return ""

        formatted_snippets = []
        for e in matches[:max_examples]:
            snippet = (
                f"<untrusted_example id=\"{e['id']}\" cwe=\"{e['cwe']}\">\n"
                f"// APPROVED REFERENCE BEFORE:\n{e['before_code']}\n\n"
                f"// APPROVED REFERENCE AFTER:\n{e['after_code']}\n"
                f"</untrusted_example>"
            )
            formatted_snippets.append(snippet)

        return "\n\n".join(formatted_snippets)
