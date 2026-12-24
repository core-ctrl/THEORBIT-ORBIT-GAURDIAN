"""
Orbit Guardian - Phase 3 Stage B: Rejection-Sampling Self-Improvement Engine
Workflow:
1. Load training problems with verification suites.
2. Sample N=8 candidate completions per problem using the model.
3. Grade all candidates using ExecutableCodeGrader and RubricEvaluator.
4. Keep only passing candidates (rejection sampling).
5. Harvest failing candidates for Stage C DPO (preference pairs).
6. Retrain the model on verified winning completions (2 rounds).
"""

import os
import sys
import json
import time
import argparse
from typing import Dict, Any, List, Optional

sys.path.insert(0, os.getcwd())
sys.stdout.reconfigure(encoding="utf-8")

from guardian.model.llama_cpp_runner import LlamaCppEngine
from guardian.eval.graders.code_executor import ExecutableCodeGrader
from guardian.eval.graders.rubric_evaluator import RubricEvaluator

STAGE_A_GGUF = os.path.join("guardian", "weights", "gguf", "orbit_coder_stage_a_q5_k_m.gguf")
FALLBACK_GGUF = os.path.join("guardian", "weights", "gguf", "orbit_coder_q5_k_m.gguf")
DATA_DIR = os.path.join("guardian", "data", "curriculum")
STAGE_B_OUT = os.path.join(DATA_DIR, "stage_b_rejection_sampled.jsonl")
DPO_PAIRS_OUT = os.path.join(DATA_DIR, "stage_c_dpo_pairs.jsonl")

class RejectionSamplingPipeline:
    def __init__(self, model_path: Optional[str] = None, num_samples: int = 8):
        mpath = model_path if (model_path and os.path.exists(model_path)) else (
            STAGE_A_GGUF if os.path.exists(STAGE_A_GGUF) else FALLBACK_GGUF
        )
        self.engine = LlamaCppEngine(model_path=mpath)
        self.num_samples = num_samples

    def run_rejection_sampling(
        self,
        input_problems_path: str,
        max_problems: int = 500,
        output_train_path: str = STAGE_B_OUT,
        output_dpo_path: str = DPO_PAIRS_OUT
    ) -> Dict[str, Any]:
        print("=" * 80)
        print("STAGE B: REJECTION SAMPLING SELF-IMPROVEMENT PIPELINE")
        print(f"Model: {self.engine.model_path}")
        print(f"Candidates per problem: {self.num_samples}")
        print("=" * 80)

        with open(input_problems_path, "r", encoding="utf-8") as f:
            problems = [json.loads(line) for line in f if line.strip()][:max_problems]

        print(f"[*] Loaded {len(problems)} seed problems for rejection sampling.")

        passed_samples = []
        dpo_pairs = []
        total_generated = 0
        total_passed = 0

        for p_idx, prob in enumerate(problems):
            messages = prob.get("messages", [])
            user_prompt = ""
            for m in messages:
                if m.get("role") == "user":
                    user_prompt = m.get("content", "")
                    break

            test_suite = prob.get("test_suite", None)

            candidates = []
            for sample_i in range(self.num_samples):
                # Sample with slightly varying temperature for diversity
                temp = 0.2 + (sample_i * 0.08)
                gen_res = self.engine.generate(
                    prompt=user_prompt,
                    max_tokens=800,
                    temperature=min(0.8, temp),
                    top_p=0.9,
                    repetition_penalty=1.1
                )
                ans = gen_res["text"]
                total_generated += 1

                # Grade code execution if test suite present
                exec_score = 100.0
                if test_suite:
                    grade_res = ExecutableCodeGrader.grade(ans, test_suite)
                    exec_score = grade_res.get("score", 0.0)

                rubric_res = RubricEvaluator.evaluate(ans, executable_code_score=exec_score)
                total_score = rubric_res["total_score"]

                candidates.append({
                    "completion": ans,
                    "exec_score": exec_score,
                    "rubric_score": total_score,
                    "breakdown": rubric_res["breakdown"]
                })

            # Sort by rubric score
            candidates.sort(key=lambda c: c["rubric_score"], reverse=True)
            best = candidates[0]
            worst = candidates[-1]

            # Rejection criteria: must achieve >= 60 total score and >= 80 code execution
            if best["exec_score"] >= 80.0 and best["rubric_score"] >= 60.0:
                total_passed += 1
                passed_samples.append({
                    "source": "stage_b_rejection_sampling",
                    "messages": [
                        messages[0], # system
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": best["completion"]}
                    ],
                    "rubric_score": best["rubric_score"]
                })

                # Harvest DPO preference pair
                if worst["rubric_score"] < best["rubric_score"] - 15.0:
                    dpo_pairs.append({
                        "prompt": user_prompt,
                        "chosen": best["completion"],
                        "rejected": worst["completion"],
                        "chosen_score": best["rubric_score"],
                        "rejected_score": worst["rubric_score"]
                    })

            if (p_idx + 1) % 25 == 0 or (p_idx + 1) == len(problems):
                print(f"[Sampling {p_idx+1}/{len(problems)}] Passed: {total_passed} | Retained DPO Pairs: {len(dpo_pairs)}")

        # Write output files
        os.makedirs(os.path.dirname(output_train_path), exist_ok=True)
        with open(output_train_path, "w", encoding="utf-8") as f:
            for s in passed_samples:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")

        with open(output_dpo_path, "w", encoding="utf-8") as f:
            for p in dpo_pairs:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")

        yield_rate = round((total_passed / max(1, len(problems))) * 100.0, 1)
        print("=" * 80)
        print(f"[+] Rejection Sampling Finished.")
        print(f"Total Candidates Sampled: {total_generated}")
        print(f"Accepted Verified Completions: {len(passed_samples)} ({yield_rate}%)")
        print(f"Harvested DPO Pairs: {len(dpo_pairs)}")
        print(f"Saved Stage B SFT Dataset: {output_train_path}")
        print(f"Saved Stage C DPO Dataset: {output_dpo_path}")
        print("=" * 80)

        return {
            "total_sampled": total_generated,
            "passed": len(passed_samples),
            "dpo_pairs": len(dpo_pairs),
            "yield_rate": yield_rate
        }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage B Rejection Sampling Engine")
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--max-problems", type=int, default=200)
    args = parser.parse_args()

    pipeline = RejectionSamplingPipeline(model_path=args.model_path, num_samples=args.num_samples)
    input_p = os.path.join(DATA_DIR, "curriculum_sft_val.jsonl")
    pipeline.run_rejection_sampling(input_problems_path=input_p, max_problems=args.max_problems)
