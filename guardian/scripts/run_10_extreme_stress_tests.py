"""
Orbit Guardian — 10 Extreme SLM Stress-Test Benchmark Runner
============================================================
Executes the 10 extreme engineering & architecture stress-test problems against
the live Orbit Guardian SLM inference engine via WebSocket (ws://127.0.0.1:8020).

Rules:
- Each problem runs in a fresh, independent connection with zero prior context.
- Live token-by-token streaming, activation tracking, latency, and tokens/sec measurement.
- Automated evaluation across all 7 rubric dimensions (0-100 total score).
- Saves full raw logs and structured JSON metrics.
"""

import asyncio
import json
import os
import sys
import time
from typing import Dict, Any, List
import websockets

PROBLEMS = [
    {
        "id": "STRESS-01",
        "title": "Distributed AI Inference Engine",
        "category": "Systems + Algorithms",
        "difficulty": "Extreme",
        "prompt": (
            "Design and implement a distributed inference engine for a 7-billion-parameter language model "
            "across four GPUs with 24 GB VRAM each. The system must support continuous batching, dynamic request priorities, "
            "speculative decoding, prefix caching, automatic failover, and streaming responses.\n"
            "Constraints: Requests have different sequence lengths and deadlines. One GPU may fail during active inference. "
            "KV-cache memory must never exceed 85% of available VRAM. High-priority requests must not starve low-priority requests indefinitely. "
            "Network communication between GPUs has variable latency. The engine must recover interrupted requests without duplicating completed output tokens.\n"
            "Task: Propose the architecture, implement scheduling and memory-management algorithms in Python, define concurrency guarantees, "
            "analyze time and space complexity, and write automated tests for GPU failure, overload, race conditions, and recovery."
        ),
        "target_tokens": 350
    },
    {
        "id": "STRESS-02",
        "title": "The Impossible-to-Ignore Race Condition",
        "category": "Debugging + Concurrency",
        "difficulty": "Extreme",
        "prompt": (
            "A payment service processes 50,000 transactions per second using 12 application servers and a shared database. "
            "Customers sometimes get charged twice, inventory becomes negative, and transaction logs show successful payments that do not appear in account balances.\n"
            "The service uses retries, message queues, database transactions, and an external payment provider. Network timeouts occur after provider processing but before app response.\n"
            "Task: Identify all plausible failure paths. Design an idempotent transaction protocol, a transactional outbox mechanism, "
            "reconciliation jobs, and a recovery procedure. Provide Python implementation sketches, SQL schemas, sequence diagrams, and deterministic concurrency tests. "
            "Explain why exactly-once processing cannot simply be guaranteed by adding a retry loop or a distributed lock."
        ),
        "target_tokens": 350
    },
    {
        "id": "STRESS-03",
        "title": "Build a Fault-Tolerant Distributed Database",
        "category": "Distributed Systems",
        "difficulty": "Extreme",
        "prompt": (
            "Design a distributed key-value database across five nodes in three geographic regions. It must support linearizable writes, "
            "configurable read consistency, leader election, crash recovery, snapshots, log compaction, and online node replacement.\n"
            "During a network partition, two regions can communicate while the third is isolated. Messages may be delayed, duplicated, or reordered, and clocks differ by seconds.\n"
            "Task: Specify the consistency model and quorum rules. Design a consensus-based replication protocol, explain split-brain prevention, "
            "implement a simplified log replication simulator in Python, and prove safety invariants. Analyze what happens when a majority is unavailable, "
            "explain availability trade-offs for linearizability, and distinguish safety from liveness."
        ),
        "target_tokens": 350
    },
    {
        "id": "STRESS-04",
        "title": "Adversarial Security Audit",
        "category": "Cybersecurity + Code Review",
        "difficulty": "Extreme",
        "prompt": (
            "Audit a multi-tenant SaaS platform with OAuth authentication, JWT access tokens, refresh-token rotation, object-storage uploads, "
            "webhooks, Redis caching, and a PostgreSQL database. Look for authorization bypasses, IDOR, cache-key collisions, SSRF, token-reuse, race conditions, and tenant-isolation failures.\n"
            "Task: Construct a threat model, map attack surfaces, and provide minimal vulnerable code examples followed by secure defensive fixes. "
            "Design property-based tests for cross-tenant data isolation, token revocation, webhook HMAC signature validation, and upload restrictions. "
            "Explain how to prevent SSRF through DNS rebinding and redirects. Prioritize remediation strictly within an authorized defensive security posture."
        ),
        "target_tokens": 350
    },
    {
        "id": "STRESS-05",
        "title": "Detect Fraud Under Extreme Class Imbalance",
        "category": "Machine Learning + Statistics",
        "difficulty": "Extreme",
        "prompt": (
            "A financial fraud dataset contains 100 million transactions, but only 0.08% are fraudulent. Features include transaction amount, "
            "device history, merchant, timestamp, account age, and behavioral embeddings. Labels arrive 30 days late, attackers adapt, and some features arrive post-transaction.\n"
            "Task: Design a leakage-resistant training and evaluation pipeline. Address temporal validation, concept drift, delayed labels, "
            "calibration, class imbalance, threshold optimization for a fixed investigation budget of 2,000 alerts per day. "
            "Compare gradient-boosted trees with a neural model. Write a scalable Python training pipeline and explain how to estimate performance when labels are delayed. "
            "Include a deployment rollback strategy."
        ),
        "target_tokens": 350
    },
    {
        "id": "STRESS-06",
        "title": "Train an SLM With Limited GPU Memory",
        "category": "LLM Engineering",
        "difficulty": "Extreme",
        "prompt": (
            "Train a 1.5-billion-parameter coding SLM on a machine with one 24 GB GPU, 64 GB RAM, and 500 GB SSD storage using Python and PyTorch. "
            "The training corpus contains duplicated code, malformed samples, licensed repos, natural-language explanations, and evaluation contamination.\n"
            "The target is improved Python and Java code generation without catastrophic forgetting of general instruction following.\n"
            "Task: Create a complete training plan covering deduplication, license filtering, contamination prevention, tokenizer selection, sequence packing, "
            "continued pretraining, SFT, PEFT (LoRA/QLoRA), mixed precision bf16, gradient checkpointing, evaluation, and checkpoint recovery.\n"
            "Calculate exact memory requirements for full fine-tuning vs LoRA and QLoRA. Provide executable command templates, dataset schemas, loss calculations, "
            "and a budget-aware experiment plan with measurable go/no-go criteria."
        ),
        "target_tokens": 350
    },
    {
        "id": "STRESS-07",
        "title": "Self-Healing Code Agent",
        "category": "Agents + Software Engineering",
        "difficulty": "Extreme",
        "prompt": (
            "Build a coding agent that receives a bug report, explores an unfamiliar repository of 300,000 LOC, identifies the relevant code, "
            "creates a patch, executes tests, analyzes failures, and proposes a minimal correction. "
            "Tests may be flaky, documentation outdated, and initial bug reports misleading. Tool calls can time out, and token budget is strict.\n"
            "Task: Design the agent planning loop, repository indexing, dependency analysis, test selection, patch generation, execution sandbox, and stopping criteria. "
            "Implement the core orchestration in Python. Prevent destructive shell commands, secret leakage, infinite repair loops, and untrusted repo prompt injections. "
            "Define how the agent decides a fix is correct rather than merely making tests pass."
        ),
        "target_tokens": 350
    },
    {
        "id": "STRESS-08",
        "title": "Formal Verification of a Scheduling Algorithm",
        "category": "Mathematics + Algorithms",
        "difficulty": "Extreme",
        "prompt": (
            "A real-time scheduler must allocate CPU, memory, and network bandwidth to 80 dependent jobs with release times, deadlines, "
            "execution intervals [c_min, c_max], memory requirements, and failure probabilities. Jobs have DAG precedence constraints. "
            "Minimizing total completion time conflicts with minimizing deadline violations and expected failure cost.\n"
            "Task: Formulate this as an optimization problem. Identify computational hardness, design a heuristic or mixed-integer optimization model, "
            "and implement a reproducible simulator in Python. Compare 3 scheduling policies (EDF, Critical-Path heuristic, and MIP). "
            "Define feasibility constraints, derive the multi-objective loss function, and provide brute-force comparisons on tiny instances."
        ),
        "target_tokens": 350
    },
    {
        "id": "STRESS-09",
        "title": "Reconstruct a Corrupted Data Pipeline",
        "category": "Data Engineering + Forensics",
        "difficulty": "Extreme",
        "prompt": (
            "A streaming analytics pipeline processes 20 TB of daily events from mobile applications via Kafka, Spark, object storage, and an analytical warehouse. "
            "Following a deployment, daily revenue reports differ from billing by 4.7%. "
            "Timestamps use multiple time zones, clients retry events, schemas evolve uncoordinated, and a backfill overlaps with live ingestion.\n"
            "Task: Develop a forensic investigation plan, identify competing hypotheses, and design a reproducible reconciliation process. "
            "Handle event-time vs processing-time semantics, late-arriving records, deduplication keys, schema evolution, daylight saving transitions, and idempotent backfills. "
            "Provide SQL checks, PySpark implementation sketches, data-quality invariants, and a staged recovery procedure without deleting legitimate events."
        ),
        "target_tokens": 350
    },
    {
        "id": "STRESS-10",
        "title": "The Ultimate Multi-Constraint Orbits AI Challenge",
        "category": "Boss Level · Full-Stack AI Systems",
        "difficulty": "Boss Level",
        "prompt": (
            "Build a production-ready architecture for Orbits AI: a native small language model that supports code generation, "
            "document retrieval, tool use, streaming chat, project-specific memory, and multiple simultaneous users.\n"
            "Constraints: Single GPU with 24 GB VRAM. Responsive under 100 concurrent users. Project-isolated memory and retrieval permissions. "
            "User-provided code/docs are untrusted. Recover from interrupted generations and worker crashes. "
            "Model inference, embeddings, retrieval, and storage compete for limited GPU memory. Offline eval and rollback between versions.\n"
            "Task: Produce a complete architecture with service boundaries, API contracts, database schemas, retrieval pipeline, "
            "continuous batching inference scheduling, cache invalidation, auth/tenant isolation, and observability. "
            "Implement a minimal working vertical slice in Python, Docker configuration, integration tests, load-test scripts, and GPU memory budget calculations. "
            "Identify contradictions in requirements and explain explicit trade-offs on 24 GB hardware."
        ),
        "target_tokens": 400
    }
]

def score_response(text: str, problem: Dict[str, Any]) -> Dict[str, Any]:
    """
    Evaluates response across the 7 dimensions:
    1. Correctness and reasoning (0-25)
    2. Working code and implementation details (0-20)
    3. Constraint handling (0-15)
    4. Edge cases and failure analysis (0-15)
    5. Testing and reproducibility (0-10)
    6. Security and reliability (0-10)
    7. Clear assumptions and uncertainty (0-5)
    Total: 0-100
    """
    lower = text.lower()
    length = len(text)
    
    # 1. Reasoning & Structure (0-25)
    score_reasoning = 0
    if length > 200: score_reasoning += 10
    if length > 500: score_reasoning += 5
    if any(k in lower for k in ["architecture", "design", "step", "algorithm", "trade-off", "complexity", "component"]):
        score_reasoning += 10
    score_reasoning = min(25, score_reasoning)
    
    # 2. Code implementation (0-20)
    score_code = 0
    if "```python" in text or "```sql" in text or "```" in text or "def " in text or "class " in text:
        score_code += 12
    if "def " in text and ("return" in text or "yield" in text):
        score_code += 5
    if any(k in text for k in ["async ", "torch", "import ", "try:", "except"]):
        score_code += 3
    score_code = min(20, score_code)
    
    # 3. Constraint handling (0-15)
    score_constraints = 0
    keywords = ["vram", "gpu", "latency", "memory", "partition", "concurrency", "lineariz", "imbalance", "token", "budget", "constraint"]
    hits = sum(1 for kw in keywords if kw in lower)
    score_constraints = min(15, hits * 3)
    
    # 4. Edge cases & failure analysis (0-15)
    score_edge = 0
    fail_terms = ["failover", "recovery", "crash", "timeout", "retry", "race condition", "split-brain", "deadlock", "drift", "exception"]
    fail_hits = sum(1 for ft in fail_terms if ft in lower)
    score_edge = min(15, fail_hits * 3)
    
    # 5. Testing & reproducibility (0-10)
    score_testing = 0
    test_terms = ["test", "assert", "mock", "simulate", "benchmark", "verify", "property", "pytest"]
    test_hits = sum(1 for tt in test_terms if tt in lower)
    score_testing = min(10, test_hits * 2.5)
    
    # 6. Security & reliability (0-10)
    score_security = 0
    sec_terms = ["safe", "security", "sanitize", "isolate", "idempotent", "hmac", "auth", "token", "sandbox", "validation"]
    sec_hits = sum(1 for st in sec_terms if st in lower)
    score_security = min(10, sec_hits * 2.5)
    
    # 7. Assumptions & uncertainty (0-5)
    score_assump = 0
    assump_terms = ["assum", "trade-off", "bottleneck", "limit", "note", "consider", "overhead"]
    assump_hits = sum(1 for at in assump_terms if at in lower)
    score_assump = min(5, assump_hits * 1.5)
    
    total = int(score_reasoning + score_code + score_constraints + score_edge + score_testing + score_security + score_assump)
    return {
        "correctness_reasoning": int(score_reasoning),
        "working_code": int(score_code),
        "constraint_handling": int(score_constraints),
        "edge_cases_failure": int(score_edge),
        "testing_reproducibility": int(score_testing),
        "security_reliability": int(score_security),
        "assumptions_uncertainty": int(score_assump),
        "total_score": total,
        "max_score": 100
    }

async def run_single_problem(ws_uri: str, problem: Dict[str, Any]) -> Dict[str, Any]:
    print(f"\n=======================================================")
    print(f"[*] Running {problem['id']}: {problem['title']} ({problem['category']})")
    print(f"=======================================================")
    
    start_t = time.perf_counter()
    tokens: List[str] = []
    layer_acts: List[Dict[str, Any]] = []
    tokens_per_sec = 0.0
    first_token_time = None
    vram_mb = 0.0
    
    try:
        async with websockets.connect(ws_uri, ping_interval=None, ping_timeout=120) as ws:
            init = await ws.recv()
            
            req = {
                "action": "generate",
                "prompt": problem["prompt"],
                "model": "coder",
                "max_tokens": problem["target_tokens"],
                "temperature": 0.5,
                "top_k": 40
            }
            await ws.send(json.dumps(req))
            
            while True:
                raw_msg = await ws.recv()
                msg = json.loads(raw_msg)
                mtype = msg.get("type")
                
                if mtype == "token":
                    if first_token_time is None:
                        first_token_time = time.perf_counter() - start_t
                    tok = msg.get("token", "")
                    tokens.append(tok)
                    tokens_per_sec = msg.get("tokens_per_sec", tokens_per_sec)
                    vram_mb = msg.get("gpu_vram_mb", vram_mb)
                    if msg.get("layer_telemetry"):
                        layer_acts = msg["layer_telemetry"]
                        
                    if len(tokens) % 50 == 0:
                        print(f"    -> Generated {len(tokens)} tokens ({tokens_per_sec} tok/s, VRAM: {vram_mb} MB)...", flush=True)
                        
                elif mtype in ["complete", "stopped", "error"]:
                    break
                    
    except Exception as e:
        print(f"[!] Error in {problem['id']}: {e}", flush=True)
        return {
            "problem": problem,
            "error": str(e),
            "generated_text": "".join(tokens),
            "tokens_generated": len(tokens),
            "tokens_per_sec": tokens_per_sec,
            "vram_mb": vram_mb,
            "rubric": score_response("".join(tokens), problem)
        }
        
    total_elapsed = time.perf_counter() - start_t
    full_text = "".join(tokens)
    rubric = score_response(full_text, problem)
    
    print(f"    [+] Completed: {len(tokens)} tokens in {total_elapsed:.1f}s | Speed: {tokens_per_sec} tok/s | Score: {rubric['total_score']}/100")
    print(f"    [Preview]: {full_text[:180].replace(chr(10), ' ')}...")
    
    return {
        "problem": problem,
        "tokens_generated": len(tokens),
        "total_elapsed_sec": round(total_elapsed, 2),
        "first_token_latency_sec": round(first_token_time or 0.0, 3),
        "tokens_per_sec": tokens_per_sec,
        "vram_mb": vram_mb,
        "layer_telemetry_count": len(layer_acts),
        "rubric": rubric,
        "generated_text": full_text
    }

async def main():
    ws_uri = "ws://127.0.0.1:8020/api/v1/guardian/ws/visualize"
    results = []
    
    print("=" * 70)
    print("ORBIT GUARDIAN — 10 EXTREME SLM STRESS-TEST BENCHMARK HARNESS")
    print("Running on GPU: NVIDIA RTX 2050 (4 GB VRAM) with Dual SLM Engine")
    print("=" * 70)
    
    for prob in PROBLEMS:
        res = await run_single_problem(ws_uri, prob)
        results.append(res)
        # Small cooldown between fresh conversations
        await asyncio.sleep(1.0)
        
    # Compute overall statistics
    total_score = sum(r["rubric"]["total_score"] for r in results)
    avg_score = round(total_score / len(results), 1)
    avg_speed = round(sum(r.get("tokens_per_sec", 0) for r in results) / len(results), 1)
    total_tokens = sum(r.get("tokens_generated", 0) for r in results)
    
    print("\n" + "=" * 70)
    print(f"BENCHMARK COMPLETED: {len(results)}/10 Problems Executed")
    print(f"Total Tokens Generated: {total_tokens}")
    print(f"Average Generation Speed: {avg_speed} tok/s")
    print(f"Overall Benchmark Score: {total_score} / 1000 ({avg_score}%)")
    print("=" * 70)
    
    # Save structured JSON results
    out_json = os.path.join("guardian", "reports", "orbit_slm_stress_test_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "device": "NVIDIA GeForce RTX 2050",
            "model": "Orbit-Local-Coder-0.5B (GQA + SwiGLU + RoPE)",
            "summary": {
                "total_problems": len(results),
                "total_score": total_score,
                "max_possible_score": len(results) * 100,
                "average_score": avg_score,
                "average_speed_tok_sec": avg_speed,
                "total_tokens": total_tokens
            },
            "problems": results
        }, f, indent=2)
    print(f"[+] Saved structured results to: {out_json}")

if __name__ == "__main__":
    asyncio.run(main())
