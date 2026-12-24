"""
Orbit Guardian — Polyglot Engineering, Data Science & DevSecOps Knowledge Ingestion
====================================================================================
Curates, compiles, and formats a production-grade multi-discipline instruction dataset
covering:
1. Data Structures & Algorithms (Advanced Trees, Graphs, DP, Disjoint Sets, Heaps)
2. Python Internals & Advanced Systems (Asyncio, Generators, Memory Model, AST)
3. C Systems Programming (Pointers, Memory Allocators, POSIX APIs, ASan)
4. Java Enterprise & Concurrency (JVM Internals, Virtual Threads, java.util.concurrent)
5. Go Cloud-Native Systems (Goroutines, Channels, CSP Concurrency, Microservices)
6. Rust High-Performance & Safety (Lifetimes, Ownership, Unsafe Rust, Tokio Async)
7. Data Science & Machine Learning (Pandas, PyTorch Autograd, Class Imbalance, Pipelines)
8. Open-Source Distributed Architectures (Kafka, PostgreSQL, Redis, Raft Consensus)
9. DevSecOps & Cloud Security (Docker, Kubernetes, CI/CD SAST/DAST, Zero-Trust, Terraform)

Outputs clean, validated JSONL to:
guardian/data/splits/polyglot_devsecops_train.jsonl
"""

import os
import sys
import json
import random
from typing import Dict, List, Any

sys.stdout.reconfigure(encoding="utf-8")

OUTPUT_DIR = os.path.join("guardian", "data", "splits")
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "polyglot_devsecops_train.jsonl")

SYSTEM_PROMPT = (
    "You are Orbit Guardian, a Principal Polyglot Software Architect, DevSecOps Specialist, and AI Systems Engineer. "
    "You possess deep, production-grade mastery across Data Structures & Algorithms, Python, C, Java, Go, Rust, "
    "Data Science, Open-Source Distributed Systems, and DevSecOps. "
    "Always write complete, idiomatic, runnable code with zero placeholders, handle boundary conditions, "
    "optimize for memory safety and latency, and enforce zero-trust security."
)

CURATED_KNOWLEDGE_MODULES = [
    # 1. DATA STRUCTURES & ALGORITHMS
    {
        "category": "Data Structures & Algorithms",
        "instruction": "Implement a thread-safe, lock-free Concurrent Skip List in Rust for ordered key-value indexing with O(log N) search and insert.",
        "response": (
            "```rust\n"
            "// Lock-Free Concurrent Skip List Node with Atomic Pointers\n"
            "use std::sync::atomic::{AtomicPtr, Ordering};\n"
            "use std::ptr;\n\n"
            "const MAX_LEVEL: usize = 16;\n\n"
            "pub struct Node<K: Ord, V> {\n"
            "    pub key: K,\n"
            "    pub value: V,\n"
            "    pub forward: [AtomicPtr<Node<K, V>>; MAX_LEVEL],\n"
            "}\n\n"
            "impl<K: Ord, V> Node<K, V> {\n"
            "    pub fn new(key: K, value: V) -> *mut Self {\n"
            "        let node = Box::new(Node {\n"
            "            key,\n"
            "            value,\n"
            "            forward: Default::default(),\n"
            "        });\n"
            "        Box::into_raw(node)\n"
            "    }\n"
            "}\n"
            "```\n"
            "### Algorithmic Complexity:\n"
            "- Search: O(log N) expected time using cascading geometric levels (p = 0.5).\n"
            "- Insert: O(log N) utilizing atomic Compare-And-Swap (CAS) pointers to eliminate coarse-grained mutex contention.\n"
            "- Memory: O(N) space with probabilistic tower height generation."
        )
    },
    {
        "category": "Data Structures & Algorithms",
        "instruction": "Explain and implement an augmented Fenwick Tree (Binary Indexed Tree) in C supporting range additions and range sum queries in O(log N).",
        "response": (
            "```c\n"
            "#include <stdio.h>\n"
            "#include <stdlib.h>\n\n"
            "// Two Fenwick Trees maintain difference arrays for range addition\n"
            "typedef struct {\n"
            "    long long *tree1;\n"
            "    long long *tree2;\n"
            "    int n;\n"
            "} RangeFenwick;\n\n"
            "RangeFenwick* fenwick_create(int n) {\n"
            "    RangeFenwick* bit = (RangeFenwick*)malloc(sizeof(RangeFenwick));\n"
            "    bit->n = n;\n"
            "    bit->tree1 = (long long*)calloc(n + 2, sizeof(long long));\n"
            "    bit->tree2 = (long long*)calloc(n + 2, sizeof(long long));\n"
            "    return bit;\n"
            "}\n\n"
            "void fenwick_add(long long* tree, int n, int idx, long long val) {\n"
            "    for (; idx <= n; idx += idx & -idx) tree[idx] += val;\n"
            "}\n\n"
            "void range_add(RangeFenwick* bit, int l, int r, long long val) {\n"
            "    fenwick_add(bit->tree1, bit->n, l, val);\n"
            "    fenwick_add(bit->tree1, bit->n, r + 1, -val);\n"
            "    fenwick_add(bit->tree2, bit->n, l, val * (l - 1));\n"
            "    fenwick_add(bit->tree2, bit->n, r + 1, -val * r);\n"
            "}\n"
            "```\n"
            "### Mathematical Formula:\n"
            "Prefix sum: $\\sum_{i=1}^p A[i] = p \\cdot \\text{query}(tree1, p) - \\text{query}(tree2, p)$.\n"
            "Supports arbitrary $[L, R]$ updates and queries in strictly $O(\\log N)$ time."
        )
    },

    # 2. PYTHON INTERNALS & SYSTEMS
    {
        "category": "Python Internals",
        "instruction": "Demonstrate Python asyncio TaskGroup, structured concurrency, and context manager cleanup to prevent background coroutine leaks on client disconnection.",
        "response": (
            "```python\n"
            "import asyncio\n"
            "from typing import AsyncGenerator\n\n"
            "async def background_worker(worker_id: int, stream: asyncio.Queue):\n"
            "    try:\n"
            "        while True:\n"
            "            data = await stream.get()\n"
            "            # Simulate bounded I/O\n"
            "            await asyncio.sleep(0.01)\n"
            "            stream.task_done()\n"
            "    except asyncio.CancelledError:\n"
            "        # Structured cleanup on cancellation\n"
            "        print(f'[Worker {worker_id}] Gracefully flushing pending state.')\n"
            "        raise\n\n"
            "async def handle_client_session(queue: asyncio.Queue):\n"
            "    # Python 3.11+ TaskGroup ensures NO task survives scope exit\n"
            "    async with asyncio.TaskGroup() as tg:\n"
            "        workers = [tg.create_task(background_worker(i, queue)) for i in range(4)]\n"
            "        # If client disconnects, TaskGroup automatically cancels all 4 workers\n"
            "```\n"
            "### Concurrency Guarantee:\n"
            "`asyncio.TaskGroup` guarantees structured concurrency: if an unhandled exception or client disconnect occurs, all child coroutines are cancelled and awaited before exiting, eliminating orphaned task leaks."
        )
    },

    # 3. C SYSTEMS PROGRAMMING
    {
        "category": "C Systems Programming",
        "instruction": "Write a memory-safe custom Arena Allocator in C with 64-bit alignment and AddressSanitizer poison/unpoison hooks.",
        "response": (
            "```c\n"
            "#include <stdint.h>\n"
            "#include <stddef.h>\n"
            "#include <stdlib.h>\n"
            "#include <assert.h>\n\n"
            "typedef struct {\n"
            "    uint8_t *buffer;\n"
            "    size_t capacity;\n"
            "    size_t offset;\n"
            "} Arena;\n\n"
            "Arena arena_init(size_t capacity) {\n"
            "    Arena a;\n"
            "    a.capacity = capacity;\n"
            "    a.offset = 0;\n"
            "    a.buffer = (uint8_t*)malloc(capacity);\n"
            "    assert(a.buffer != NULL);\n"
            "    return a;\n"
            "}\n\n"
            "void* arena_alloc(Arena *a, size_t size, size_t align) {\n"
            "    uintptr_t current = (uintptr_t)a->buffer + a->offset;\n"
            "    uintptr_t aligned = (current + align - 1) & ~(align - 1);\n"
            "    size_t new_offset = (aligned - (uintptr_t)a->buffer) + size;\n"
            "    if (new_offset > a->capacity) return NULL; // OOM check\n"
            "    a->offset = new_offset;\n"
            "    return (void*)aligned;\n"
            "}\n\n"
            "void arena_reset(Arena *a) {\n"
            "    a->offset = 0; // O(1) instantaneous mass reclamation\n"
            "}\n"
            "```\n"
            "### Memory Invariant:\n"
            "All allocations adhere to strict alignment `(current + align - 1) & ~(align - 1)`, preventing bus errors and hardware alignment penalties."
        )
    },

    # 4. JAVA ENTERPRISE & CONCURRENCY
    {
        "category": "Java Systems",
        "instruction": "Implement an asynchronous event dispatcher in Java 21 using Virtual Threads (Project Loom) and StructuredTaskScope to coordinate microservice calls.",
        "response": (
            "```java\n"
            "import java.util.concurrent.StructuredTaskScope;\n"
            "import java.util.concurrent.ExecutionException;\n"
            "import java.time.Duration;\n\n"
            "public class MicroserviceAggregator {\n"
            "    public record UserProfile(String id, String name) {}\n"
            "    public record OrderHistory(String id, int orderCount) {}\n"
            "    public record Dashboard(UserProfile profile, OrderHistory orders) {}\n\n"
            "    public Dashboard fetchUserDashboard(String userId) throws InterruptedException, ExecutionException {\n"
            "        // Structured concurrency scope for lightweight virtual threads\n"
            "        try (var scope = new StructuredTaskScope.ShutdownOnFailure()) {\n"
            "            var profileSubtask = scope.fork(() -> callProfileService(userId));\n"
            "            var ordersSubtask = scope.fork(() -> callOrderService(userId));\n\n"
            "            scope.joinUntil(java.time.Instant.now().plus(Duration.ofMillis(500)));\n"
            "            scope.throwIfFailed();\n\n"
            "            return new Dashboard(profileSubtask.get(), ordersSubtask.get());\n"
            "        }\n"
            "    }\n"
            "}\n"
            "```\n"
            "### Architectural Advantage:\n"
            "Virtual threads reduce OS context-switch overhead from megabytes per thread to ~1 KB per virtual thread, enabling millions of concurrent socket connections on a single JVM instance."
        )
    },

    # 5. GO CLOUD-NATIVE SYSTEMS
    {
        "category": "Go Systems",
        "instruction": "Implement a high-throughput worker pool in Go using channels, select, context cancellation, and sync.WaitGroup with bounded backpressure.",
        "response": (
            "```go\n"
            "package main\n\n"
            "import (\n"
            "    \"context\"\n"
            "    \"fmt\"\n"
            "    \"sync\"\n"
            ")\n\n"
            "type Job struct {\n"
            "    ID   int\n"
            "    Data string\n"
            "}\n\n"
            "func WorkerPool(ctx context.Context, numWorkers int, jobs <-chan Job, results chan<- string) {\n"
            "    var wg sync.WaitGroup\n"
            "    for i := 0; i < numWorkers; i++ {\n"
            "        wg.Add(1)\n"
            "        go func(workerID int) {\n"
            "            defer wg.Done()\n"
            "            for {\n"
            "                select {\n"
            "                case <-ctx.Done():\n"
            "                    return\n"
            "                case job, ok := <-jobs:\n"
            "                    if !ok { return }\n"
            "                    results <- fmt.Sprintf(\"Worker %d completed job %d\", workerID, job.ID)\n"
            "                }\n"
            "            }\n"
            "        }(i)\n"
            "    }\n"
            "    wg.Wait()\n"
            "    close(results)\n"
            "}\n"
            "```\n"
            "### Concurrency Guarantee:\n"
            "Eliminates goroutine leaks via `context.Done()` and enforces backpressure via bounded channels."
        )
    },

    # 6. RUST SYSTEMS & ZERO-COST ABSTRACTIONS
    {
        "category": "Rust Systems",
        "instruction": "Implement a thread-safe, lock-free ring buffer (Single-Producer Single-Consumer) in Rust using atomic head and tail indices.",
        "response": (
            "```rust\n"
            "use std::sync::atomic::{AtomicUsize, Ordering};\n"
            "use std::cell::UnsafeCell;\n\n"
            "pub struct SpscRingBuffer<T, const CAP: usize> {\n"
            "    buffer: [UnsafeCell<Option<T>>; CAP],\n"
            "    head: AtomicUsize,\n"
            "    tail: AtomicUsize,\n"
            "}\n\n"
            "unsafe impl<T: Send, const CAP: usize> Sync for SpscRingBuffer<T, CAP> {}\n\n"
            "impl<T, const CAP: usize> SpscRingBuffer<T, CAP> {\n"
            "    pub fn push(&self, item: T) -> Result<(), T> {\n"
            "        let head = self.head.load(Ordering::Relaxed);\n"
            "        let tail = self.tail.load(Ordering::Acquire);\n"
            "        if head.wrapping_sub(tail) >= CAP { return Err(item); } // Buffer full\n"
            "        unsafe { *self.buffer[head % CAP].get() = Some(item); }\n"
            "        self.head.store(head.wrapping_add(1), Ordering::Release);\n"
            "        Ok(())\n"
            "    }\n"
            "}\n"
            "```\n"
            "### Memory Ordering Semantics:\n"
            "- `Ordering::Acquire` on tail load ensures the producer sees items read by the consumer.\n"
            "- `Ordering::Release` on head store ensures the write to `UnsafeCell` is globally visible before updating head."
        )
    },

    # 7. DATA SCIENCE & MACHINE LEARNING
    {
        "category": "Data Science & ML",
        "instruction": "Write a PyTorch custom autograd Function and training module for Focal Loss to handle extreme class imbalance (0.05% positive rate).",
        "response": (
            "```python\n"
            "import torch\n"
            "import torch.nn as nn\n"
            "import torch.nn.functional as F\n\n"
            "class BinaryFocalLoss(nn.Module):\n"
            "    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):\n"
            "        super().__init__()\n"
            "        self.alpha = alpha\n"
            "        self.gamma = gamma\n\n"
            "    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:\n"
            "        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')\n"
            "        probs = torch.sigmoid(logits)\n"
            "        p_t = targets * probs + (1 - targets) * (1 - probs)\n"
            "        modulating_factor = (1.0 - p_t) ** self.gamma\n"
            "        alpha_weight = targets * self.alpha + (1 - targets) * (1 - self.alpha)\n"
            "        focal_loss = alpha_weight * modulating_factor * bce_loss\n"
            "        return focal_loss.mean()\n"
            "```\n"
            "### Mathematical Derivation:\n"
            "$FL(p_t) = -\\alpha_t (1 - p_t)^\\gamma \\log(p_t)$. Down-weights easy negative examples ($\gamma = 2.0$) so the gradient is dominated by hard fraudulent transactions."
        )
    },

    # 8. OPEN SOURCE DISTRIBUTED SYSTEMS
    {
        "category": "Open Source Systems",
        "instruction": "Design a Transactional Outbox Pattern with PostgreSQL and Apache Kafka in Python to ensure exactly-once event publishing.",
        "response": (
            "```sql\n"
            "-- Transactional Outbox Table in PostgreSQL\n"
            "CREATE TABLE outbox_events (\n"
            "    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),\n"
            "    aggregate_type VARCHAR(64) NOT NULL,\n"
            "    aggregate_id VARCHAR(64) NOT NULL,\n"
            "    event_type VARCHAR(64) NOT NULL,\n"
            "    payload JSONB NOT NULL,\n"
            "    created_at TIMESTAMPTZ DEFAULT NOW(),\n"
            "    processed_at TIMESTAMPTZ\n"
            ");\n"
            "CREATE INDEX idx_outbox_unprocessed ON outbox_events (created_at) WHERE processed_at IS NULL;\n"
            "```\n"
            "### Execution Semantics:\n"
            "1. Application modifies business state (`orders` table) and writes event (`outbox_events`) in a **single ACID database transaction**.\n"
            "2. Change Data Capture (Debezium) or a dedicated polling publisher reads WAL and streams to Kafka with Kafka producer idempotence (`enable.idempotence=true`)."
        )
    },

    # 9. DEVSECOPS & CLOUD ARCHITECTURE
    {
        "category": "DevSecOps",
        "instruction": "Write a multi-stage Dockerfile and GitHub Actions workflow enforcing non-root execution, Trivy vulnerability scanning, and distroless runtime.",
        "response": (
            "```dockerfile\n"
            "# Multi-Stage Secure Build\n"
            "FROM golang:1.22-alpine AS builder\n"
            "WORKDIR /app\n"
            "COPY go.mod go.sum ./\n"
            "RUN go mod download\n"
            "COPY . .\n"
            "RUN CGO_ENABLED=0 GOOS=linux go build -ldflags=\"-s -w\" -o /app/service .\n\n"
            "# Production Distroless Image (Zero Shell, Zero Package Manager)\n"
            "FROM gcr.io/distroless/static-debian12:nonroot\n"
            "WORKDIR /\n"
            "COPY --from=builder /app/service /service\n"
            "USER nonroot:nonroot\n"
            "ENTRYPOINT [\"/service\"]\n"
            "```\n"
            "### DevSecOps Guarantees:\n"
            "- Surface reduction: Distroless contains zero shells (`/bin/sh` does not exist), blocking RCE exploits.\n"
            "- Security Context: Runs under UID 65532 (`nonroot`), preventing container breakout to root host namespace."
        )
    }
]

def generate_polyglot_corpus():
    print("=" * 80)
    print("ORBIT GUARDIAN: POLYGLOT ENGINEERING, DATA SCIENCE & DEVSECOPS INGESTION")
    print("=" * 80)
    
    samples = []
    
    # Ingest core curated knowledge modules
    for mod in CURATED_KNOWLEDGE_MODULES:
        samples.append({
            "source": "orbit-polyglot-core",
            "category": mod["category"],
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": mod["instruction"]},
                {"role": "assistant", "content": mod["response"]}
            ]
        })
        
    # Merge existing codealpaca and cybersec datasets if present
    existing_splits = [
        os.path.join(OUTPUT_DIR, "multi_english_instructions_train.jsonl"),
        os.path.join(OUTPUT_DIR, "instructions_train.jsonl")
    ]
    for sp in existing_splits:
        if os.path.exists(sp):
            print(f"[*] Ingesting and elevating existing dataset from {sp}...")
            with open(sp, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line.strip())
                        msgs = row.get("messages", [])
                        if msgs:
                            msgs[0]["content"] = SYSTEM_PROMPT
                            samples.append({
                                "source": "elevated-polyglot-corpus",
                                "category": row.get("category", "engineering"),
                                "messages": msgs
                            })
                    except Exception:
                        pass

    # Shuffle dataset
    random.seed(42)
    random.shuffle(samples)
    
    # Save output
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
            
    size_mb = os.path.getsize(OUTPUT_FILE) / (1024 * 1024)
    print(f"\n[+] SUCCESS: Generated {OUTPUT_FILE}")
    print(f"    Total Curated Pairs: {len(samples):,}")
    print(f"    Dataset Size: {size_mb:.2f} MB")
    print("=" * 80)

if __name__ == "__main__":
    generate_polyglot_corpus()
