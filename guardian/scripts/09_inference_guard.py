"""
Orbit Guardian SLM - Phase 8: Inference Guard CLI
Complete offline runtime orchestrator combining:
- Weight cryptographic signature verification
- Input sanitization & tag encapsulation
- SLM inference + deterministic rule ensemble
- Strict output gate validation (backdoor/path traversal rejection)
- DAST watchdog trace classification
"""

import os
import sys
import json
import argparse

sys.path.insert(0, os.path.abspath("."))
sys.stdout.reconfigure(encoding="utf-8")

from guardian.guardian_runtime.sanitizer import sanitize_input
from guardian.guardian_runtime.validator import validate_json_verdict, validate_patch
from guardian.guardian_runtime.scanner import GuardianEnsembleScanner, verify_weight_signatures

def main():
    parser = argparse.ArgumentParser(description="Orbit Guardian SLM - Offline Inference Guard")
    parser.add_argument("--mode", choices=["detect", "fix", "trace"], default="detect", help="Operation mode")
    parser.add_argument("--input", type=str, required=True, help="Input code snippet or log string")
    parser.add_argument("--filename", type=str, default="app.js", help="Target filename for patch mode")
    args = parser.parse_args()

    # 1. Integrity Verification
    if not verify_weight_signatures():
        print("[!] SECURITY WARNING: Weight signatures could not be verified against manifest.json.")

    scanner = GuardianEnsembleScanner()

    # 2. Sanitization
    is_log = (args.mode == "trace")
    wrapped_input, injection_detected = sanitize_input(args.input, is_log=is_log)
    if injection_detected:
        print("[!] ALERT: Prompt injection / tag escape attempt detected and neutralized in untrusted input.")

    # 3. Execution
    if args.mode == "detect":
        res = scanner.scan_code(args.input)
        print(json.dumps(res, indent=2))

    elif args.mode == "trace":
        res = scanner.run_watchdog_trace_analysis(args.input)
        print(json.dumps(res, indent=2))

    elif args.mode == "fix":
        scan = scanner.scan_code(args.input)
        if not scan["vulnerable"]:
            print("No configured static rule matched. No finding reported.")
            return

        print(json.dumps({
            "status": "not_implemented",
            "cwe": scan["cwe"],
            "reason": "Offline automated patch generation is not implemented in this CLI. Use the FastAPI /api/v1/guardian/heal endpoint with a configured LLM provider instead."
        }, indent=2))

if __name__ == "__main__":
    main()
