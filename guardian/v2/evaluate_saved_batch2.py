"""
Comparison of Old vs New Trustworthy Grader Scores on Saved Batch 2 Baseline Outputs
"""

import os
import sys
sys.path.insert(0, os.getcwd())
import json
from guardian.v2.grader import TrustworthyGrader

SAVED_RESULTS_PATH = "guardian/reports/batch2_senior_benchmark_results.json"

def main():
    with open(SAVED_RESULTS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("=" * 115)
    print("COMPARISON: OLD RUBRIC EVALUATOR vs. NEW TRUSTWORTHY GRADER ON BATCH 2 OUTPUTS")
    print("=" * 115)
    header = f"{'ID':<5} | {'Problem Title':<32} | {'Old Tot':<8} | {'New Tot':<8} | {'Old Code':<9} | {'New Code':<9} | {'Reasoning':<10} | {'Diagnostics'}"
    print(header)
    print("-" * 115)

    old_total_avg = 0.0
    new_total_avg = 0.0

    for p in data["problems"]:
        qid = p["id"]
        title = p["title"]
        old_tot = p["score"]
        old_code = p["breakdown"]["code"]
        old_reason = p["breakdown"]["reasoning"]

        res = TrustworthyGrader.grade(p["full_answer"], qid)
        new_tot = res["total_score"]
        new_code = res["breakdown"]["code"]
        new_reason = res["breakdown"]["reasoning"]
        msg = res["code_telemetry"]["message"]

        old_total_avg += old_tot
        new_total_avg += new_tot

        print(f"{qid:<5} | {title:<32} | {old_tot:<8.1f} | {new_tot:<8.1f} | {old_code:<9.1f} | {new_code:<9.1f} | {new_reason:<10.1f} | {msg[:35]}")

    n = len(data["problems"])
    old_total_avg /= n
    new_total_avg /= n
    print("=" * 115)
    print(f"AVERAGE SCORE: Old Rubric: {old_total_avg:.1f}/100.0  -->  New Trustworthy Grader: {new_total_avg:.1f}/100.0")
    print("=" * 115 + "\n")

if __name__ == "__main__":
    main()
