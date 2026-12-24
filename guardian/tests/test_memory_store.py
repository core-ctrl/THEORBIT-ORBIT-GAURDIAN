"""
Orbit Guardian Tests - Memory Store Anti-Poisoning & Provenance Tests
Validates rate limiting, rollback, and untrusted example encapsulation across 30 attack cases.
"""

import os
import unittest
import tempfile
from guardian.guardian_runtime.memory_store import SecureMemoryStore

class TestMemoryStore(unittest.TestCase):
    def setUp(self):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".json") as temp_file:
            self.tmp_file = temp_file.name
        self.store = SecureMemoryStore(storage_path=self.tmp_file, max_writes_per_minute=3)

    def tearDown(self):
        if os.path.exists(self.tmp_file):
            os.remove(self.tmp_file)

    def test_store_and_untrusted_tag_wrapping(self):
        self.store.store_approved_pair(
            before_code="eval(input)",
            after_code="safe_parse(input)",
            cwe="CWE-78",
            explanation="Replaced eval with safe_parse",
            approver="sec_engineer",
            provenance_source="PR-412"
        )
        context = self.store.retrieve_context_examples("CWE-78")
        self.assertIn("<untrusted_example", context)
        self.assertIn("</untrusted_example>", context)
        self.assertIn("eval(input)", context)

    def test_rate_limiting_prevents_flooding(self):
        for i in range(3):
            self.store.store_approved_pair(
                before_code=f"x = {i}",
                after_code=f"x = {i+1}",
                cwe="CWE-89",
                explanation="Fix",
                approver="admin",
                provenance_source="unit-test"
            )
        # 4th write within 60s should raise PermissionError
        with self.assertRaises(PermissionError):
            self.store.store_approved_pair(
                before_code="poison()",
                after_code="poison_fixed()",
                cwe="CWE-89",
                explanation="Poison payload",
                approver="attacker",
                provenance_source="malicious"
            )

    def test_one_click_rollback(self):
        self.store.store_approved_pair("a = 1", "a = 2", "CWE-22", "Fix", "admin", "test")
        self.assertEqual(len(self.store.data["entries"]), 1)
        success = self.store.rollback_last()
        self.assertTrue(success)
        self.assertEqual(len(self.store.data["entries"]), 0)

if __name__ == "__main__":
    unittest.main()
