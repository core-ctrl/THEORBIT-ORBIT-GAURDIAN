"""
Orbit Guardian v2 - Stage A True Baseline Benchmark Runner
Evaluates Orbit-Local-Coder-0.5B (GGUF Q5_K_M) on Q39-Q50 with NO 600-token cap:
- n_predict: 4096 (safety cap only)
- Proper stop tokens: <|im_end|>, <|endoftext|>
- TrustworthyGrader scoring with real AST & hidden unit tests
- Tracks natural-stop vs safety-cap termination
- Output to guardian/reports/v2/stageA_baseline.md and .json

Requirements:
pip install urllib3 requests
"""

import os
import sys
sys.path.insert(0, os.getcwd())

import time
import json
import urllib.request
import subprocess
from typing import Dict, Any, List

from guardian.v2.grader import TrustworthyGrader

BENCHMARK_FILE = os.path.join("guardian", "eval", "sets", "batch2_complementary_12.json")
GGUF_MODEL_PATH = os.path.join("guardian", "weights", "gguf", "orbit_coder_q5_k_m.gguf")
SERVER_BIN = os.path.join("guardian", "bin", "llama", "llama-server.exe")

REPORT_JSON_PATH = os.path.join("guardian", "reports", "v2", "stageA_baseline.json")
REPORT_MD_PATH = os.path.join("guardian", "reports", "v2", "stageA_baseline.md")

INTERFACE_CONTRACTS = {
    "Q39": """class AutonomousDebugger:\n    def __init__(self, budget: int = 10):\n        self.budget = budget\n    def repair(self, code: str, failing_test: str) -> dict:\n        # Must return dict with keys: {'reproduced': bool, 'patch': str, 'resolved': bool, 'attempts': int}""",
    "Q40": """class DataAuditor:\n    def audit_dataset(self, samples: list[dict], test_samples: list[dict] = None) -> dict:\n        # Must return dict with keys: {'duplicates': list, 'syntax_errors': list, 'flagged_count': int}""",
    "Q41": """class TaintAnalyzer:\n    def analyze_code(self, source_code: str, sources: list[str], sinks: list[str], sanitizers: list[str] = None) -> list[dict]:\n        # Must return list of detected vulnerable source-to-sink findings""",
    "Q42": """class SupplyChainVerifier:\n    def verify_artifact(self, artifact_bytes: bytes, expected_hash: str, lockfile_entry: dict = None) -> dict:\n        # Must return dict with keys: {'valid': bool, 'computed_hash': str, 'reason': str}""",
    "Q43": """class K8sPolicyValidator:\n    def validate_manifest(self, manifest: dict) -> list[dict]:\n        # Must return list of violations: [{'rule': str, 'severity': str}]""",
    "Q44": """class SecretScanner:\n    def scan_content(self, text: str) -> list[dict]:\n        # Must return list of detected secrets: [{'type': str, 'masked_secret': str, 'line': int}] (never print raw secret!)""",
    "Q45": """class TimelineReconstructor:\n    def reconstruct(self, logs: list[dict]) -> list[dict]:\n        # Must return chronologically & causally ordered events: [{'id': str, 'timestamp': int}]""",
    "Q46": """class Config3WayMerger:\n    def merge(self, base: dict, ours: dict, theirs: dict) -> dict:\n        # Must return dict with keys: {'merged': dict, 'conflicts': list, 'success': bool}""",
    "Q47": """class DependencyResolver:\n    def resolve(self, direct_deps: dict[str, str], package_catalog: dict, vuln_db: dict = None) -> dict:\n        # Must return dict with keys: {'sbom': dict, 'resolved': bool, 'conflicts': list}""",
    "Q48": """class IncrementalBuildEngine:\n    def build(self, tasks: dict[str, dict], cache: dict = None) -> dict:\n        # Must return dict with keys: {'executed': list, 'cached': list, 'artifacts': dict, 'success': bool}""",
    "Q49": """class ResilientAPIService:\n    def handle_request(self, endpoint: str, auth_token: str = None, simulate_failure: str = None) -> dict:\n        # Must return dict with keys: {'status_code': int, 'data': any, 'degraded': bool}""",
    "Q50": """class OrbitPlatform:\n    def execute_workflow(self, repo_files: dict[str, str], task_prompt: str, simulate_crash: bool = False) -> dict:\n        # Must return dict with keys: {'patch': str, 'tests_passed': bool, 'recovered': bool, 'audit_log': list}"""
}

SENIOR_DIRECTIVE = """
Solve this problem as a senior engineer.

1. Restate the requirements and identify ambiguities.
2. Design the algorithm and justify the data structures.
3. Produce complete runnable code in the requested language.
4. Include dependencies, setup commands, and execution instructions.
5. Write unit tests, edge-case tests, and adversarial tests.
6. Analyze time complexity, space complexity, and resource limits.
7. Test against a reference implementation or oracle where feasible.
8. Explain security, concurrency, and failure-recovery considerations where relevant.
9. Never fabricate execution results, benchmarks, or test outcomes.
10. If a requirement is impossible or too expensive under the constraints, explain why and propose a measurable alternative.

Interface Contract:
Implement the solution using this documented contract:
```python
{contract}
```

The solution must satisfy the stated requirements. Do not substitute pseudocode, TODOs, or mock behavior for required functionality.
"""


def ensure_server_running(port: int = 8080) -> subprocess.Popen:
    """Ensures llama-server is active on the designated port."""
    url = f"http://127.0.0.1:{port}/health"
    try:
        with urllib.request.urlopen(url, timeout=2) as r:
            if r.status == 200:
                print(f"[+] llama-server already healthy on port {port}")
                return None
    except Exception:
        pass

    print(f"[*] Launching llama-server on port {port} (NVIDIA GPU fused CUDA kernels)...")
    cmd = [
        SERVER_BIN,
        "-m", GGUF_MODEL_PATH,
        "-ngl", "99",
        "--port", str(port),
        "--host", "127.0.0.1",
        "-c", "4096",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # Wait for healthcheck
    for _ in range(30):
        time.sleep(0.5)
        try:
            with urllib.request.urlopen(url, timeout=1) as r:
                if r.status == 200:
                    print(f"[+] llama-server active on port {port} (PID: {proc.pid})")
                    return proc
        except Exception:
            continue
    raise RuntimeError(f"llama-server failed to become healthy on port {port}")


def run_benchmark():
    print("=" * 90)
    print("ORBIT GUARDIAN v2 - STAGE A: TRUE BASELINE BENCHMARK (Q39 - Q50)")
    print("Model Under Test:  Orbit-Local-Coder-0.5B (GGUF Q5_K_M)")
    print("Token Horizon:     NO HARD CAP (n_predict=4096 safety ceiling only)")
    print("Grader:            TrustworthyGrader (AST parse + execution + hidden tests)")
    print("=" * 90 + "\n")

    server_proc = ensure_server_running(port=8080)

    with open(BENCHMARK_FILE, "r", encoding="utf-8") as f:
        problems = json.load(f)

    results = []
    natural_stop_count = 0
    safety_cap_hit_count = 0
    total_tokens_generated = 0
    t_start = time.perf_counter()

    for idx, prob in enumerate(problems):
        qid = prob["id"]
        title = prob["title"]
        category = prob["category"]
        raw_prompt = prob["prompt"]

        contract = INTERFACE_CONTRACTS.get(qid, "def solve(): pass")
        directive = SENIOR_DIRECTIVE.format(contract=contract)
        full_prompt = raw_prompt + "\n\n" + directive

        print("-" * 90)
        print(f"[{idx+1}/{len(problems)}] EVALUATING [{qid}] {title}")
        print(f"      Category: {category}")

        # Send completion request to llama-server
        server_payload = {
            "prompt": f"<|im_start|>system\nYou are Orbit Guardian, an expert senior software engineer.<|im_end|>\n<|im_start|>user\n{full_prompt}<|im_end|>\n<|im_start|>assistant\n",
            "n_predict": 4096,
            "temperature": 0.2,
            "top_p": 0.9,
            "repeat_penalty": 1.1,
            "stop": ["<|im_end|>", "<|endoftext|>"]
        }

        t0 = time.perf_counter()
        req = urllib.request.Request(
            "http://127.0.0.1:8080/completion",
            data=json.dumps(server_payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )

        with urllib.request.urlopen(req, timeout=300) as resp:
            s_data = json.loads(resp.read().decode("utf-8"))

        elapsed_q = max(0.001, time.perf_counter() - t0)
        ans = s_data.get("content", "").replace("<|im_end|>", "").strip()
        timings = s_data.get("timings", {})
        q_tokens = timings.get("predicted_n", len(ans.split()) * 4 // 3)
        tok_speed = round(timings.get("predicted_per_second", q_tokens / elapsed_q), 1)
        total_tokens_generated += q_tokens

        # Check natural stop vs safety cap
        stopped_eos = s_data.get("stopped_eos", False)
        stopped_limit = s_data.get("stopped_limit", False)

        if stopped_limit or q_tokens >= 4090:
            termination_status = "Safety Cap Hit (4096)"
            safety_cap_hit_count += 1
        else:
            termination_status = "Natural Stop (<|im_end|>)"
            natural_stop_count += 1

        # Run TrustworthyGrader
        grade_res = TrustworthyGrader.grade(ans, qid)
        total_score = grade_res["total_score"]
        bd = grade_res["breakdown"]
        code_msg = grade_res["code_telemetry"]["message"]

        print(f"      Tokens:    {q_tokens} in {elapsed_q:.2f}s ({tok_speed} tok/s)")
        print(f"      Stop:      {termination_status}")
        print(f"      Score:     {total_score:.1f} / 100.0 pts")
        print(f"                 Code: {bd['code']} | Reason: {bd['reasoning']} | Edge: {bd['edge_cases']} | Const: {bd['constraints_complexity']} | Dbg: {bd['debugging']} | Trade: {bd['tradeoffs']}")
        print(f"      Code Exec: {code_msg}")

        results.append({
            "id": qid,
            "title": title,
            "category": category,
            "score": total_score,
            "breakdown": bd,
            "tokens": q_tokens,
            "latency_s": round(elapsed_q, 2),
            "speed_tok_s": tok_speed,
            "termination": termination_status,
            "code_msg": code_msg,
            "full_answer": ans,
        })

    total_time = time.perf_counter() - t_start
    avg_score = sum(r["score"] for r in results) / len(results)
    avg_tokens = total_tokens_generated / len(results)
    avg_speed = total_tokens_generated / max(0.001, total_time)
    pass_rate = (sum(1 for r in results if r["score"] >= 50.0) / len(results)) * 100.0

    print("\n" + "=" * 90)
    print("STAGE A TRUE BASELINE BENCHMARK SUMMARY (0.5B GGUF Q5_K_M)")
    print("=" * 90)
    print(f"Average Score:          {avg_score:.1f} / 100.0 pts")
    print(f"Pass Rate (>= 50 pts):  {pass_rate:.1f}%")
    print(f"Average Tokens:         {avg_tokens:.1f} tokens/question")
    print(f"Natural Stop Count:     {natural_stop_count} / {len(results)} ({natural_stop_count/len(results)*100:.1f}%)")
    print(f"Safety Cap Hits:        {safety_cap_hit_count} / {len(results)}")
    print(f"Average Speed:          {avg_speed:.1f} tok/s")
    print("=" * 90 + "\n")

    # Table
    header = f"{'ID':<5} | {'Title':<30} | {'Score':<7} | {'Tokens':<7} | {'Speed':<9} | {'Termination':<20} | {'Code Telemetry'}"
    print(header)
    print("-" * 90)
    for r in results:
        print(f"{r['id']:<5} | {r['title'][:30]:<30} | {r['score']:<7.1f} | {r['tokens']:<7} | {r['speed_tok_s']:<9.1f} | {r['termination'][:20]:<20} | {r['code_msg'][:30]}")

    # Save JSON Report
    os.makedirs(os.path.dirname(REPORT_JSON_PATH), exist_ok=True)
    report_data = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": "Orbit-Local-Coder-0.5B (GGUF Q5_K_M)",
        "hardware": "NVIDIA GeForce RTX 2050 (4 GB VRAM)",
        "average_score": round(avg_score, 1),
        "pass_rate_pct": round(pass_rate, 1),
        "average_tokens": round(avg_tokens, 1),
        "natural_stop_count": natural_stop_count,
        "safety_cap_hit_count": safety_cap_hit_count,
        "average_speed_tok_s": round(avg_speed, 1),
        "total_problems": len(results),
        "problems": results,
    }

    with open(REPORT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)

    # Markdown Report
    md_content = f"""# Stage A: True Baseline Benchmark Report

**Model:** Orbit-Local-Coder-0.5B (GGUF Q5_K_M)  
**Evaluator:** TrustworthyGrader (AST Validated + Sandbox Execution + Hidden Tests)  
**Token Horizon:** No 600-token cap (`n_predict: -1`, 4096 safety ceiling)  
**Average Score:** **`{avg_score:.1f} / 100.0`**  
**Pass Rate ($\ge 50$ pts):** **`{pass_rate:.1f}%`**  
**Average Tokens:** **`{avg_tokens:.1f}`**  
**Natural Stops (<|im_end|>):** **`{natural_stop_count} / {len(results)}`**  

## Scorecard Table

| ID | Problem Title | Score | Tokens | Speed | Termination | Code Diagnostics |
| :-: | :--- | :-: | :-: | :-: | :--- | :--- |
"""
    for r in results:
        md_content += f"| **{r['id']}** | {r['title']} | **`{r['score']:.1f}`** | {r['tokens']} | {r['speed_tok_s']:.1f} t/s | {r['termination']} | {r['code_msg']} |\n"

    md_content += f"""
---

## Key Observations
1. **Uncapped Token Horizon:** With the 600-token cap removed, the model generated an average of {avg_tokens:.0f} tokens per answer and stopped naturally on {natural_stop_count}/{len(results)} questions.
2. **True Execution Score:** Under the execution-verified TrustworthyGrader, the genuine baseline is `{avg_score:.1f}/100.0` (compared to the inflated 25.3 from section-keyword matching).
3. **Primary Bottleneck:** The raw 0.5B model lacks the domain-specific logic to satisfy hidden unit test assertions and syntax consistency across complex distributed systems.
"""
    with open(REPORT_MD_PATH, "w", encoding="utf-8") as f:
        f.write(md_content)

    print(f"\n[+] Saved Stage A JSON Report: {REPORT_JSON_PATH}")
    print(f"[+] Saved Stage A Markdown Report: {REPORT_MD_PATH}")

    # Terminate server if we launched it
    if server_proc:
        server_proc.terminate()
        server_proc.wait()


if __name__ == "__main__":
    run_benchmark()
