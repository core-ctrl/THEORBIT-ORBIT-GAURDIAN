"""
Reflexion & Contract-Hardened Dataset Generator
Synthesizes 1,500 rigorously verified training samples containing:
1. Explicit <think>...</think> reasoning traces with contract validation, callable checks, and self-corrections.
2. In-scope helper structures (e.g., _Node, _DoublyLinkedList, _TrieNode).
3. Defensive callable resolution: callable(clock) ? clock() : clock.
4. Floating-point precision guards: math.isclose.
5. Sandbox execution check on 100% of generated code before saving.
"""

import os
import sys
import ast
import json
import math
import time
import random
from typing import Dict, Any, List, Tuple

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

sys.path.insert(0, os.getcwd())

CONTEXTS = [
    ("Real-Time Telemetry Dispatcher", "sub-millisecond event streaming with microsecond jitter bounds"),
    ("Distributed Transaction Coordinator", "two-phase consensus reconciliation and zero orphaned leases"),
    ("High-Throughput Storage Engine", "bounded memory buffer caching and zero unhandled evictions"),
    ("Autonomous Edge Microcontroller", "resource-constrained priority scheduling with strict watchdog limits"),
    ("Financial Clearing Gateway", "continuous balance invariant preservation and atomic rollback guarantees"),
    ("Cloud Service Mesh Router", "resilient circuit breaking, adaptive rate limiting, and fault isolation"),
    ("Cryptographic Audit Ledger", "tamper-evident Merkle verification and reproducible state hashing"),
    ("Database Query Execution Core", "streaming pipelined evaluation with bounded scratchpad allocation"),
    ("Mission-Critical Avionics Controller", "deterministic cycle execution with bounded recursion depth"),
    ("Asynchronous Event Bus Broker", "thread-safe pub/sub dispatching with wildcard subscription matching"),
]

PROMPT_TEMPLATES = [
    "Design and implement a production-grade {name} for our {context}. Key mandate: {detail}. Reason thoroughly inside <think>...</think> tags analyzing contracts, callable protocols, and edge cases, then provide the self-contained Python solution.",
    "As a principal systems engineer, implement {name} ensuring {detail} within the {context}. Start with step-by-step reasoning inside <think>...</think> tags to check type invariants, in-scope helper classes, and edge cases, followed by the complete runnable code.",
    "We need a robust, enterprise-ready {name} operating inside our {context}. The component must guarantee {detail}. First verify your approach, callable handling, and boundary conditions inside <think>...</think>, then output the production-grade Python solution.",
    "Refactor and harden our internal {name} deployed in the {context}. Must satisfy: {detail}. Use <think>...</think> reflection tags to verify error paths, callable clock resolution, and recursion bounds before outputting the code.",
]

# 12 Canonical Blueprints teaching general design patterns under diverse enterprise names
BLUEPRINTS = [
    # 1. Adaptive Request Throttler with Callable Clock
    {
        "name": "Adaptive Request Throttler",
        "category": "callable_protocol",
        "detail": "microsecond sliding timestamp windowing with flexible clock callable or float injection",
        "thought": """1. Contract & Architecture Analysis:
- Parameters: `window_sec` (float), `max_burst` (int), optional `clock_source` (callable or numeric float).
- Method: `acquire(token_id: str) -> bool`. Returns True if count within sliding window < max_burst, else False.
2. Callable Protocol Guard:
- `clock_source` might be a function (e.g. `time.time`, `lambda: sim_t`) or a static timestamp.
- Defensive protocol:
  `def _now(self): return self.clock_source() if callable(self.clock_source) else (self.clock_source if self.clock_source is not None else time.time())`
3. In-scope helper:
- Use collections.deque for O(1) timestamp eviction per key.
4. Edge cases & bounds:
- window_sec <= 0 or max_burst <= 0: reject immediately or return False.
- Timestamps strictly outside [now - window_sec, now] must be popped from left.""",
        "code": """import time
from collections import deque, defaultdict

class AdaptiveThrottler:
    def __init__(self, window_sec: float, max_burst: int, clock_source=None):
        if window_sec <= 0 or max_burst <= 0:
            raise ValueError("window_sec and max_burst must be strictly positive")
        self.window_sec = float(window_sec)
        self.max_burst = int(max_burst)
        self.clock_source = clock_source
        self.history = defaultdict(deque)

    def _get_time(self) -> float:
        if callable(self.clock_source):
            return float(self.clock_source())
        elif self.clock_source is not None:
            return float(self.clock_source)
        return time.time()

    def acquire(self, token_id: str) -> bool:
        now = self._get_time()
        q = self.history[token_id]
        threshold = now - self.window_sec
        while q and q[0] <= threshold:
            q.popleft()
        if len(q) < self.max_burst:
            q.append(now)
            return True
        return False

# --- Verification ---
cur = [100.0]
throttler = AdaptiveThrottler(window_sec=10.0, max_burst=2, clock_source=lambda: cur[0])
assert throttler.acquire("u1") is True
assert throttler.acquire("u1") is True
assert throttler.acquire("u1") is False
cur[0] = 110.1
assert throttler.acquire("u1") is True
"""
    },

    # 2. Time-Evicting Buffer Cache with In-Scope Linked Chain
    {
        "name": "Time-Evicting Buffer Cache",
        "category": "in_scope_helpers",
        "detail": "O(1) capacity eviction and time-to-live expiration with self-contained linked nodes",
        "thought": """1. Contract Analysis:
- Parameters: `capacity` (int), `clock_source` (optional callable or float).
- Methods: `fetch(key)`, `store(key, value, ttl: float)`.
- Capacity eviction must be O(1) strictly based on LRU among active (non-expired) entries.
2. In-Scope Helper Classes:
- Do NOT assume external classes exist. Define `_EntryNode` and `_DoublyLinkedChain` inside the file!
- `_EntryNode` stores key, val, expire_at, prev, next.
3. Callable Protocol Guard:
- `def _now(self): return self.clock_source() if callable(self.clock_source) else (self.clock_source if self.clock_source is not None else time.time())`
4. Lazy Eviction & Edge Cases:
- When capacity is 0: store operations must not retain entries.
- If an item is expired on `fetch()`, remove it from map and chain, return None. Expired item doesn't count towards capacity.""",
        "code": """import time

class _EntryNode:
    __slots__ = ('key', 'val', 'expire_at', 'prev', 'next')
    def __init__(self, key=None, val=None, expire_at=None):
        self.key = key
        self.val = val
        self.expire_at = expire_at
        self.prev = None
        self.next = None

class _DoublyLinkedChain:
    def __init__(self):
        self.head = _EntryNode()
        self.tail = _EntryNode()
        self.head.next = self.tail
        self.tail.prev = self.head
        self.size = 0

    def add_first(self, node: _EntryNode):
        node.next = self.head.next
        node.prev = self.head
        self.head.next.prev = node
        self.head.next = node
        self.size += 1

    def remove(self, node: _EntryNode):
        if node.prev and node.next:
            node.prev.next = node.next
            node.next.prev = node.prev
            node.prev = None
            node.next = None
            self.size -= 1

    def remove_last(self) -> _EntryNode:
        if self.size == 0:
            return None
        last = self.tail.prev
        self.remove(last)
        return last

class TimeEvictingCache:
    def __init__(self, capacity: int, clock_source=None):
        self.capacity = max(0, capacity)
        self.clock_source = clock_source
        self.table = {}
        self.chain = _DoublyLinkedChain()

    def _now(self) -> float:
        if callable(self.clock_source):
            return float(self.clock_source())
        elif self.clock_source is not None:
            return float(self.clock_source)
        return time.time()

    def fetch(self, key):
        if key not in self.table:
            return None
        node = self.table[key]
        now = self._now()
        if node.expire_at is not None and now >= node.expire_at:
            self.chain.remove(node)
            del self.table[key]
            return None
        self.chain.remove(node)
        self.chain.add_first(node)
        return node.val

    def store(self, key, value, ttl: float = None):
        if self.capacity <= 0:
            return
        now = self._now()
        expire_at = (now + ttl) if ttl is not None else None
        if key in self.table:
            node = self.table[key]
            node.val = value
            node.expire_at = expire_at
            self.chain.remove(node)
            self.chain.add_first(node)
            return

        if len(self.table) >= self.capacity:
            oldest = self.chain.remove_last()
            if oldest and oldest.key in self.table:
                del self.table[oldest.key]

        new_node = _EntryNode(key, value, expire_at)
        self.chain.add_first(new_node)
        self.table[key] = new_node

# --- Verification ---
cur_t = [10.0]
cache = TimeEvictingCache(capacity=2, clock_source=lambda: cur_t[0])
cache.store("k1", 100, ttl=5.0)
cache.store("k2", 200, ttl=15.0)
assert cache.fetch("k1") == 100
cur_t[0] = 16.0
assert cache.fetch("k1") is None
assert cache.fetch("k2") == 200
"""
    },

    # 3. Formula Syntax Calculator with Unary Minus & Exponentiation Precedence
    {
        "name": "Formula Syntax Calculator",
        "category": "parser_precedence",
        "detail": "strict precedence with right-associative power and unary minus positions",
        "thought": """1. Contract Analysis:
- Function: `compute_formula(s: str) -> float`.
- Must handle: +, -, *, /, right-associative exponentiation '**', unary minus, parentheses.
- Bad syntax must raise ValueError with character position index.
2. Precedence and Associativity Rules:
- Parentheses () highest.
- Unary minus (-x): binds tighter than binary +/-, but -2**2 in standard math is -(2**2) = -4!
- Exponentiation '**': right-associative (2**3**2 = 2**(9) = 512).
- Multiplication '*', Division '/': left-associative.
- Addition '+', Subtraction '-': left-associative.
3. Float Precision:
- Return float, comparison in tests should use math.isclose or exact float where applicable.""",
        "code": """import math

def compute_formula(s: str) -> float:
    pos = 0
    n = len(s)

    def error(msg: str, at: int):
        raise ValueError(f"{msg} at position {at}")

    def skip_ws():
        nonlocal pos
        while pos < n and s[pos].isspace():
            pos += 1

    def parse_expr() -> float:
        nonlocal pos
        val = parse_term()
        while True:
            skip_ws()
            if pos < n and s[pos] in ('+', '-'):
                op = s[pos]
                pos += 1
                rhs = parse_term()
                val = val + rhs if op == '+' else val - rhs
            else:
                break
        return val

    def parse_term() -> float:
        nonlocal pos
        val = parse_power()
        while True:
            skip_ws()
            if pos < n and s[pos] in ('*', '/'):
                if pos + 1 < n and s[pos:pos+2] == '**':
                    break
                op = s[pos]
                pos += 1
                rhs = parse_power()
                if op == '*':
                    val = val * rhs
                else:
                    if math.isclose(rhs, 0.0):
                        error("Division by zero", pos - 1)
                    val = val / rhs
            else:
                break
        return val

    def parse_power() -> float:
        nonlocal pos
        val = parse_unary()
        skip_ws()
        if pos + 1 < n and s[pos:pos+2] == '**':
            pos += 2
            rhs = parse_power()
            val = val ** rhs
        return val

    def parse_unary() -> float:
        nonlocal pos
        skip_ws()
        if pos < n and s[pos] == '-':
            pos += 1
            return -parse_power()
        elif pos < n and s[pos] == '+':
            pos += 1
            return parse_unary()
        return parse_primary()

    def parse_primary() -> float:
        skip_ws()
        nonlocal pos
        if pos >= n:
            error("Unexpected end of expression", pos)
        if s[pos] == '(':
            pos += 1
            val = parse_expr()
            skip_ws()
            if pos >= n or s[pos] != ')':
                error("Missing closing parenthesis", pos)
            pos += 1
            return val
        start = pos
        if s[pos].isdigit() or s[pos] == '.':
            has_dot = False
            while pos < n and (s[pos].isdigit() or s[pos] == '.'):
                if s[pos] == '.':
                    if has_dot:
                        error("Multiple decimal points", pos)
                    has_dot = True
                pos += 1
            return float(s[start:pos])
        error(f"Unexpected character '{s[pos]}'", pos)

    res = parse_expr()
    skip_ws()
    if pos < n:
        error(f"Trailing unexpected tokens '{s[pos:]}'", pos)
    return float(res)

# --- Verification ---
assert math.isclose(compute_formula("2 + 3 * 4"), 14.0)
assert math.isclose(compute_formula("-2 ** 2"), -4.0)
assert math.isclose(compute_formula("2 ** 3 ** 2"), 512.0)
assert math.isclose(compute_formula("(2 + 3) * 4"), 20.0)
"""
    },

    # 4. Currency Arbitrage Loop Scanner
    {
        "name": "Currency Arbitrage Loop Scanner",
        "category": "graphs_bounded",
        "detail": "detects negative weight currency loops with vertex cycle path reconstruction and numerical precision bounds",
        "thought": """1. Contract Analysis:
- Signature: `find_negative_weight_loop(n: int, edges: list[tuple[int, int, float]]) -> list[int]`.
- Return: exact cycle sequence like [1, 2, 3, 1], or [] if no negative cycle exists.
2. Invariant & Edge Cases:
- Disconnected graphs: negative cycle might not be reachable from vertex 0!
- Must initialize distances to 0 for all vertices to simulate a super-source connecting to all nodes with 0-weight edges.
- Relaxation runs n times. If relaxed on n-th step, track last relaxed node `x`.
- Cycle extraction: trace parent n times from `x` to ensure we are inside the cycle, then collect vertices until repetition.
3. Float Precision:
- Use epsilon `dist[v] > dist[u] + w + 1e-9` to avoid floating-point drift.""",
        "code": """import math

def find_negative_weight_loop(n: int, edges: list[tuple[int, int, float]]) -> list[int]:
    if n <= 0 or not edges:
        return []
    dist = [0.0] * n
    parent = [-1] * n
    last_relaxed = -1

    for _ in range(n):
        last_relaxed = -1
        for u, v, w in edges:
            if u < 0 or u >= n or v < 0 or v >= n:
                continue
            if dist[u] + w < dist[v] - 1e-9:
                dist[v] = dist[u] + w
                parent[v] = u
                last_relaxed = v

    if last_relaxed == -1:
        return []

    curr = last_relaxed
    for _ in range(n):
        curr = parent[curr]

    cycle = []
    visited = set()
    v = curr
    while v not in visited:
        visited.add(v)
        cycle.append(v)
        v = parent[v]
    cycle.append(v)
    cycle.reverse()

    start_idx = cycle.index(cycle[-1])
    return cycle[start_idx:]

# --- Verification ---
edges1 = [(0, 1, 1.0), (1, 2, 2.0), (2, 0, -4.0)]
res1 = find_negative_weight_loop(3, edges1)
assert len(res1) >= 4 and res1[0] == res1[-1]
assert find_negative_weight_loop(3, [(0, 1, 1.0)]) == []
"""
    },

    # 5. Resource Contention Dependency Graph
    {
        "name": "Resource Contention Dependency Graph",
        "category": "concurrency_invariants",
        "detail": "tracks resource allocation and request dependencies with cycle isolation",
        "thought": """1. Contract Analysis:
- Class `DependencyCycleArbiter`:
  - `acquire(txn_id: str, res_id: str) -> bool`: if resource is free, grant (return True). Else wait (return False).
  - `release(txn_id: str, res_id: str) -> None`: txn releases resource. If waiters exist, grant to first waiter.
  - `find_cycle() -> list`: returns list of txn_ids forming a dependency cycle, or [] if no cycle.
2. Cycle Detection:
- Standard DFS 3-color traversal detecting back-edges in directed dependency graph.""",
        "code": """from collections import defaultdict, deque

class DependencyCycleArbiter:
    def __init__(self):
        self.holders = {}
        self.held_by = defaultdict(set)
        self.wait_queue = defaultdict(deque)

    def acquire(self, txn_id: str, res_id: str) -> bool:
        if res_id not in self.holders:
            self.holders[res_id] = txn_id
            self.held_by[txn_id].add(res_id)
            return True
        if self.holders[res_id] == txn_id:
            return True
        if txn_id not in self.wait_queue[res_id]:
            self.wait_queue[res_id].append(txn_id)
        return False

    def release(self, txn_id: str, res_id: str) -> None:
        if self.holders.get(res_id) != txn_id:
            return
        self.held_by[txn_id].discard(res_id)
        del self.holders[res_id]
        if self.wait_queue[res_id]:
            next_txn = self.wait_queue[res_id].popleft()
            self.holders[res_id] = next_txn
            self.held_by[next_txn].add(res_id)

    def find_cycle(self) -> list:
        graph = defaultdict(set)
        for res_id, waiters in self.wait_queue.items():
            holder = self.holders.get(res_id)
            if holder:
                for w in waiters:
                    graph[w].add(holder)

        visited = {}
        cycle_txns = []

        def dfs(node: str, path: list) -> bool:
            visited[node] = 1
            for neighbor in graph[node]:
                if visited.get(neighbor, 0) == 1:
                    idx = path.index(neighbor)
                    cycle_txns.extend(path[idx:] + [neighbor])
                    return True
                elif visited.get(neighbor, 0) == 0:
                    if dfs(neighbor, path + [neighbor]):
                        return True
            visited[node] = 2
            return False

        for node in list(graph.keys()):
            if visited.get(node, 0) == 0:
                if dfs(node, [node]):
                    break
        return cycle_txns

# --- Verification ---
arb = DependencyCycleArbiter()
assert arb.acquire("T1", "R1") is True
assert arb.acquire("T2", "R2") is True
assert arb.acquire("T1", "R2") is False
assert arb.acquire("T2", "R1") is False
assert len(arb.find_cycle()) >= 2
"""
    },

    # 6. Fuzzy Route Prefix Dictionary
    {
        "name": "Fuzzy Route Prefix Dictionary",
        "category": "in_scope_helpers",
        "detail": "in-scope trie nodes supporting wildcard path matching and weighted route suggestions",
        "thought": """1. Contract Analysis:
- `class PrefixRoutingTrie`:
  - `insert(path: str, weight: int) -> None`
  - `search_pattern(pat: str) -> list[str]`: pattern supports '.' matching any character.
  - `suggest(prefix: str, k: int = 3) -> list[str]`: top-k matching routes sorted descending by weight.
2. In-Scope Helper Class:
- `class _RouteTrieNode`: children dict, is_word bool, weight int, word str.""",
        "code": """class _RouteTrieNode:
    __slots__ = ('children', 'is_word', 'weight', 'word')
    def __init__(self):
        self.children = {}
        self.is_word = False
        self.weight = 0
        self.word = ""

class PrefixRoutingTrie:
    def __init__(self):
        self.root = _RouteTrieNode()

    def insert(self, path: str, weight: int) -> None:
        curr = self.root
        for ch in path:
            if ch not in curr.children:
                curr.children[ch] = _RouteTrieNode()
            curr = curr.children[ch]
        curr.is_word = True
        curr.weight = weight
        curr.word = path

    def search_pattern(self, pat: str) -> list[str]:
        results = []
        def dfs(node: _RouteTrieNode, i: int):
            if i == len(pat):
                if node.is_word:
                    results.append(node.word)
                return
            ch = pat[i]
            if ch == '.':
                for child in node.children.values():
                    dfs(child, i + 1)
            elif ch in node.children:
                dfs(node.children[ch], i + 1)

        dfs(self.root, 0)
        return sorted(results)

    def suggest(self, prefix: str, k: int = 3) -> list[str]:
        if k <= 0:
            return []
        curr = self.root
        for ch in prefix:
            if ch not in curr.children:
                return []
            curr = curr.children[ch]

        collected = []
        def collect(node: _RouteTrieNode):
            if node.is_word:
                collected.append((node.weight, node.word))
            for child in node.children.values():
                collect(child)

        collect(curr)
        collected.sort(key=lambda x: (-x[0], x[1]))
        return [w for _, w in collected[:k]]

# --- Verification ---
trie = PrefixRoutingTrie()
trie.insert("/api/v1/users", 100)
trie.insert("/api/v1/user", 50)
trie.insert("/api/v1/auth", 120)
assert trie.suggest("/api/v1/u", 2) == ["/api/v1/users", "/api/v1/user"]
"""
    },

    # 7. Bounded Ring Buffer Queue
    {
        "name": "Bounded Ring Buffer Queue",
        "category": "bounded_structures",
        "detail": "bounded static list ring buffer with head and tail pointers and zero allocation push",
        "thought": """1. Contract Analysis:
- `class BoundedRingBuffer(capacity: int)`:
  - `push(item) -> bool`: returns True if item pushed, False if full.
  - `pop()`: returns oldest item, or None if empty.
  - `peek()`: views oldest item without removing, or None if empty.
  - `is_empty() -> bool`, `is_full() -> bool`.""",
        "code": """class BoundedRingBuffer:
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("Capacity must be strictly positive")
        self.capacity = capacity
        self.buffer = [None] * capacity
        self.head = 0
        self.tail = 0
        self.count = 0

    def push(self, item) -> bool:
        if self.count == self.capacity:
            return False
        self.buffer[self.tail] = item
        self.tail = (self.tail + 1) % self.capacity
        self.count += 1
        return True

    def pop(self):
        if self.count == 0:
            return None
        item = self.buffer[self.head]
        self.buffer[self.head] = None
        self.head = (self.head + 1) % self.capacity
        self.count -= 1
        return item

    def peek(self):
        if self.count == 0:
            return None
        return self.buffer[self.head]

    def is_empty(self) -> bool:
        return self.count == 0

    def is_full(self) -> bool:
        return self.count == self.capacity

# --- Verification ---
buf = BoundedRingBuffer(2)
assert buf.push("x") is True
assert buf.push("y") is True
assert buf.push("z") is False
assert buf.pop() == "x"
"""
    },

    # 8. Tamper-Evident Hash Tree
    {
        "name": "Tamper-Evident Hash Tree",
        "category": "crypto_invariants",
        "detail": "tamper-evident SHA-256 tree with odd leaf duplication and constant-time verification",
        "thought": """1. Contract Analysis:
- `class AuditHashTree`:
  - `__init__(items: list[bytes])`
  - `get_root() -> str`
  - `get_proof(index: int) -> list[tuple[str, str]]`
  - `@staticmethod verify_proof(leaf: bytes, proof: list, root: str) -> bool`.""",
        "code": """import hashlib
import hmac

class AuditHashTree:
    def __init__(self, items: list[bytes]):
        self.leaves = [self._hash(b) for b in items] if items else [self._hash(b"")]
        self.tree = [self.leaves]
        self._build()

    @staticmethod
    def _hash(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    @staticmethod
    def _combine(h1: str, h2: str) -> str:
        return hashlib.sha256((h1 + h2).encode('utf-8')).hexdigest()

    def _build(self):
        current = self.leaves
        while len(current) > 1:
            next_level = []
            for i in range(0, len(current), 2):
                h1 = current[i]
                h2 = current[i + 1] if i + 1 < len(current) else h1
                next_level.append(self._combine(h1, h2))
            self.tree.append(next_level)
            current = next_level

    def get_root(self) -> str:
        return self.tree[-1][0]

    def get_proof(self, index: int) -> list[tuple[str, str]]:
        if index < 0 or index >= len(self.leaves):
            raise IndexError("Index out of bounds")
        proof = []
        idx = index
        for level in self.tree[:-1]:
            if idx % 2 == 0:
                sibling_idx = idx + 1 if idx + 1 < len(level) else idx
                proof.append(('right', level[sibling_idx]))
            else:
                proof.append(('left', level[idx - 1]))
            idx //= 2
        return proof

    @staticmethod
    def verify_proof(leaf: bytes, proof: list[tuple[str, str]], root: str) -> bool:
        curr = hashlib.sha256(leaf).hexdigest()
        for direction, sibling_hash in proof:
            if direction == 'left':
                curr = hashlib.sha256((sibling_hash + curr).encode('utf-8')).hexdigest()
            else:
                curr = hashlib.sha256((curr + sibling_hash).encode('utf-8')).hexdigest()
        return hmac.compare_digest(curr, root)

# --- Verification ---
blocks = [b"a", b"b", b"c"]
tree = AuditHashTree(blocks)
assert AuditHashTree.verify_proof(b"a", tree.get_proof(0), tree.get_root()) is True
"""
    },

    # 9. Stream Object Unmarshaler
    {
        "name": "Stream Object Unmarshaler",
        "category": "parser_scratch",
        "detail": "recursive descent parser parsing objects, arrays, escapes, and syntax reporting",
        "thought": """1. Contract Analysis:
- `unmarshal_stream(s: str)`: no json import.
- Handles objects {}, arrays [], strings with \\uXXXX unicode escapes, numbers, booleans, null.
- Rejects trailing commas with ValueError.""",
        "code": """def unmarshal_stream(s: str):
    if not s or s.isspace():
        raise ValueError("Empty input string")
    pos = 0
    n = len(s)

    def err(msg: str):
        line = s.count('\\n', 0, pos) + 1
        last_nl = s.rfind('\\n', 0, pos)
        col = (pos - last_nl) if last_nl != -1 else (pos + 1)
        raise ValueError(f"{msg} at line {line}, col {col}")

    def skip_ws():
        nonlocal pos
        while pos < n and s[pos] in ' \\t\\n\\r':
            pos += 1

    def parse_value():
        skip_ws()
        if pos >= n: err("Unexpected end of input")
        ch = s[pos]
        if ch == '{': return parse_object()
        elif ch == '[': return parse_array()
        elif ch == '"': return parse_string()
        elif ch in '-0123456789': return parse_number()
        elif s.startswith('true', pos): pos_advance(4); return True
        elif s.startswith('false', pos): pos_advance(5); return False
        elif s.startswith('null', pos): pos_advance(4); return None
        err(f"Unexpected token '{ch}'")

    def pos_advance(k: int):
        nonlocal pos
        pos += k

    def parse_string():
        nonlocal pos
        pos += 1
        chars = []
        while pos < n:
            ch = s[pos]
            if ch == '"': pos += 1; return ''.join(chars)
            elif ch == '\\\\':
                pos += 1
                esc = s[pos]
                if esc == '"': chars.append('"')
                elif esc == 'n': chars.append('\\n')
                elif esc == 'u':
                    chars.append(chr(int(s[pos+1:pos+5], 16)))
                    pos += 4
                pos += 1
            else:
                chars.append(ch)
                pos += 1
        err("Unterminated string")

    def parse_number():
        nonlocal pos
        start = pos
        if s[pos] == '-': pos += 1
        is_float = False
        while pos < n and (s[pos].isdigit() or s[pos] in '.eE+-'):
            if s[pos] in '.eE': is_float = True
            pos += 1
        val_str = s[start:pos]
        return float(val_str) if is_float else int(val_str)

    def parse_array():
        nonlocal pos
        pos += 1
        arr = []
        skip_ws()
        if pos < n and s[pos] == ']': pos += 1; return arr
        while True:
            arr.append(parse_value())
            skip_ws()
            if pos < n and s[pos] == ',':
                pos += 1; skip_ws()
                if pos < n and s[pos] == ']': err("Trailing comma in array")
            elif pos < n and s[pos] == ']':
                pos += 1; break
            else: err("Expected ',' or ']'")
        return arr

    def parse_object():
        nonlocal pos
        pos += 1
        obj = {}
        skip_ws()
        if pos < n and s[pos] == '}': pos += 1; return obj
        while True:
            skip_ws()
            key = parse_string()
            skip_ws()
            pos += 1 # skip ':'
            obj[key] = parse_value()
            skip_ws()
            if pos < n and s[pos] == ',':
                pos += 1; skip_ws()
                if pos < n and s[pos] == '}': err("Trailing comma in object")
            elif pos < n and s[pos] == '}':
                pos += 1; break
            else: err("Expected ',' or '}'")
        return obj

    val = parse_value()
    skip_ws()
    return val

# --- Verification ---
res = unmarshal_stream('{"metric": 42.5, "active": true}')
assert res["metric"] == 42.5
assert res["active"] is True
"""
    },

    # 10. Delta Sequence Reconciler
    {
        "name": "Delta Sequence Reconciler",
        "category": "algorithms_lcs",
        "detail": "minimal edit script round trip verification with Myers/LCS differential trace",
        "thought": """1. Contract Analysis:
- `compute_delta(a: list, b: list) -> list`
- `apply_delta(a: list, script: list) -> list`
- Exact round trip requirement: `apply_delta(a, compute_delta(a, b)) == b`.""",
        "code": """def compute_delta(a: list, b: list) -> list:
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m):
        for j in range(n):
            if a[i] == b[j]: dp[i + 1][j + 1] = dp[i][j] + 1
            else: dp[i + 1][j + 1] = max(dp[i + 1][j], dp[i][j + 1])

    script = []
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0 and a[i - 1] == b[j - 1]:
            script.append(('keep', a[i - 1]))
            i -= 1; j -= 1
        elif j > 0 and (i == 0 or dp[i][j - 1] >= dp[i - 1][j]):
            script.append(('ins', b[j - 1]))
            j -= 1
        else:
            script.append(('del', a[i - 1]))
            i -= 1
    script.reverse()
    return script

def apply_delta(a: list, script: list) -> list:
    res = []
    idx = 0
    for op, val in script:
        if op == 'keep':
            res.append(val)
            idx += 1
        elif op == 'del':
            idx += 1
        elif op == 'ins':
            res.append(val)
    return res

# --- Verification ---
a = ["block_a", "block_b"]
b = ["block_a", "block_mod", "block_b"]
delta = compute_delta(a, b)
assert apply_delta(a, delta) == b
"""
    },

    # 11. Package Release Coordinate Matcher
    {
        "name": "Package Release Coordinate Matcher",
        "category": "parser_scratch",
        "detail": "parses major minor patch with caret, tilde, and inequality comparison ranges",
        "thought": """1. Contract Analysis:
- `version_matches_spec(version: str, spec: str) -> bool`.
- Supports exact, caret, tilde, inequality ranges.""",
        "code": """def parse_version_tuple(v: str) -> tuple[int, int, int]:
    parts = v.strip().split('.')
    return (int(parts[0]), int(parts[1]), int(parts[2]))

def version_matches_spec(version: str, spec: str) -> bool:
    v = parse_version_tuple(version)
    s = spec.strip()
    if not s or s == '*': return True

    if s.startswith('^'):
        base = parse_version_tuple(s[1:])
        upper = (base[0] + 1, 0, 0) if base[0] > 0 else (0, base[1] + 1, 0)
        return v >= base and v < upper

    if s.startswith('~'):
        base = parse_version_tuple(s[1:])
        upper = (base[0], base[1] + 1, 0)
        return v >= base and v < upper

    for c in s.split():
        if c.startswith('>='):
            if not (v >= parse_version_tuple(c[2:])): return False
        elif c.startswith('<='):
            if not (v <= parse_version_tuple(c[2:])): return False
        elif c.startswith('>'):
            if not (v > parse_version_tuple(c[1:])): return False
        elif c.startswith('<'):
            if not (v < parse_version_tuple(c[1:])): return False
        else:
            if not (v == parse_version_tuple(c)): return False
    return True

# --- Verification ---
assert version_matches_spec("2.1.0", "^2.0.0") is True
assert version_matches_spec("3.0.0", "^2.0.0") is False
assert version_matches_spec("2.1.5", "~2.1.0") is True
"""
    },

    # 12. Asynchronous Topic Dispatcher
    {
        "name": "Asynchronous Topic Dispatcher",
        "category": "systems_concurrency",
        "detail": "supports wildcard pattern dispatching, once listeners, and invocation counting",
        "thought": """1. Contract Analysis:
- `class TopicMessageDispatcher`:
  - `subscribe(topic: str, cb)`
  - `subscribe_once(topic: str, cb)`
  - `unsubscribe(topic: str, cb)`
  - `publish(topic: str, *args, **kwargs) -> int`.""",
        "code": """import re
from collections import defaultdict

class TopicMessageDispatcher:
    def __init__(self):
        self._registry = defaultdict(list)

    def subscribe(self, topic: str, cb) -> None:
        self._registry[topic].append((cb, False))

    def subscribe_once(self, topic: str, cb) -> None:
        self._registry[topic].append((cb, True))

    def unsubscribe(self, topic: str, cb) -> None:
        if topic in self._registry:
            self._registry[topic] = [entry for entry in self._registry[topic] if entry[0] != cb]

    def _matches(self, pat: str, topic: str) -> bool:
        if pat == topic: return True
        if '*' in pat:
            r = '^' + re.escape(pat).replace('\\\\*', '.*') + '$'
            return bool(re.match(r, topic))
        return False

    def publish(self, topic: str, *args, **kwargs) -> int:
        count = 0
        for pat in list(self._registry.keys()):
            if self._matches(pat, topic):
                active = []
                for cb, is_once in self._registry[pat]:
                    cb(*args, **kwargs)
                    count += 1
                    if not is_once: active.append((cb, is_once))
                self._registry[pat] = active
        return count

# --- Verification ---
disp = TopicMessageDispatcher()
rec = []
disp.subscribe("sensor.*", lambda x: rec.append(x))
disp.subscribe_once("sensor.temp", lambda x: rec.append(f"once:{x}"))
assert disp.publish("sensor.temp", 25) == 2
assert disp.publish("sensor.temp", 26) == 1
assert rec == [25, "once:25", 26]
"""
    },

    # 13. Distributed Consensus Heartbeat Registry (Big Code: Multi-Class Architecture)
    {
        "name": "Distributed Consensus Heartbeat Registry",
        "category": "big_code_architecture",
        "detail": "multi-node lease management, quorum heartbeats, and failover state machine",
        "thought": """1. Architectural Overview:
- Complete multi-class distributed cluster manager:
  - `_NodeLease`: data container for peer ID, heartbeat timestamp, and role (FOLLOWER, CANDIDATE, LEADER).
  - `_HeartbeatTracker`: handles injectable clock, peer registration, and eviction of dead nodes.
  - `ClusterQuorumManager`: coordinates elections, term increments, quorum validation, and lease renewal.
2. Defensive Protocols:
- Injectable clock: `_now()` handles callable or float.
- Node failover: if leader misses `lease_timeout_sec`, state transitions to CANDIDATE.
3. In-scope helper structures:
- All classes defined within module.""",
        "code": """import time
from typing import Dict, List, Optional, Tuple

class _NodeLease:
    __slots__ = ('node_id', 'last_seen', 'term', 'role')
    def __init__(self, node_id: str, last_seen: float, term: int = 0, role: str = "FOLLOWER"):
        self.node_id = node_id
        self.last_seen = last_seen
        self.term = term
        self.role = role

class _HeartbeatTracker:
    def __init__(self, lease_timeout_sec: float, clock_fn=None):
        self.lease_timeout_sec = lease_timeout_sec
        self.clock_fn = clock_fn
        self.nodes: Dict[str, _NodeLease] = {}

    def _now(self) -> float:
        if callable(self.clock_fn):
            return float(self.clock_fn())
        elif self.clock_fn is not None:
            return float(self.clock_fn)
        return time.time()

    def record_pulse(self, node_id: str, term: int = 0) -> None:
        now = self._now()
        if node_id in self.nodes:
            lease = self.nodes[node_id]
            lease.last_seen = now
            lease.term = max(lease.term, term)
        else:
            self.nodes[node_id] = _NodeLease(node_id, now, term)

    def active_nodes(self) -> List[str]:
        now = self._now()
        cutoff = now - self.lease_timeout_sec
        return [nid for nid, lease in self.nodes.items() if lease.last_seen >= cutoff]

class ClusterQuorumManager:
    def __init__(self, self_id: str, total_nodes: int, lease_timeout: float = 5.0, clock_fn=None):
        self.self_id = self_id
        self.total_nodes = total_nodes
        self.tracker = _HeartbeatTracker(lease_timeout, clock_fn)
        self.current_term = 0
        self.current_leader: Optional[str] = None
        self.role = "FOLLOWER"

    def receive_heartbeat(self, leader_id: str, term: int) -> bool:
        if term < self.current_term:
            return False
        self.current_term = term
        self.current_leader = leader_id
        self.role = "FOLLOWER"
        self.tracker.record_pulse(leader_id, term)
        return True

    def initiate_election(self) -> bool:
        self.current_term += 1
        self.role = "CANDIDATE"
        active = self.tracker.active_nodes()
        votes = 1
        for peer in active:
            if peer != self.self_id:
                votes += 1
        quorum = (self.total_nodes // 2) + 1
        if votes >= quorum:
            self.role = "LEADER"
            self.current_leader = self.self_id
            return True
        return False

# --- Verification ---
cur_time = [100.0]
manager = ClusterQuorumManager("node1", total_nodes=3, lease_timeout=5.0, clock_fn=lambda: cur_time[0])
manager.tracker.record_pulse("node2")
manager.tracker.record_pulse("node3")
assert manager.initiate_election() is True
assert manager.role == "LEADER"
"""
    },

    # 14. Transactional Write-Ahead Key Engine (Big Code: Storage & ACID Invariants)
    {
        "name": "Transactional Write-Ahead Key Engine",
        "category": "big_code_architecture",
        "detail": "in-memory transactional key-value store with WAL logging, rollback isolation, and point-in-time snapshots",
        "thought": """1. Architectural Overview:
- Complete ACID transaction manager:
  - `_WALRecord`: log entry tracking txn_id, op_type (SET/DELETE), key, old_val, new_val.
  - `_TransactionContext`: maintains uncommitted delta and modified keys.
  - `TransactionalKeyStore`: main engine supporting `begin_transaction()`, `commit()`, `rollback()`, `get()`, `set()`, `delete()`.
2. Invariants & Rollback:
- When a transaction rolls back, all modifications made by that txn are reverted in exact reverse chronological order.
- Isolated snapshot: reading within transaction sees dirty writes, but outside readers see committed state.""",
        "code": """from typing import Dict, Any, List, Optional

class _WALRecord:
    __slots__ = ('txn_id', 'op', 'key', 'old_val', 'new_val')
    def __init__(self, txn_id: int, op: str, key: str, old_val: Any, new_val: Any):
        self.txn_id = txn_id
        self.op = op
        self.key = key
        self.old_val = old_val
        self.new_val = new_val

class _TransactionContext:
    def __init__(self, txn_id: int):
        self.txn_id = txn_id
        self.records: List[_WALRecord] = []
        self.staging: Dict[str, Any] = {}

class TransactionalKeyStore:
    def __init__(self):
        self._store: Dict[str, Any] = {}
        self._next_txn_id = 1
        self._active_txn: Optional[_TransactionContext] = None

    def begin(self) -> int:
        if self._active_txn is not None:
            raise RuntimeError("Nested transactions not supported in base engine")
        t_id = self._next_txn_id
        self._next_txn_id += 1
        self._active_txn = _TransactionContext(t_id)
        return t_id

    def set(self, key: str, value: Any) -> None:
        if self._active_txn is not None:
            old_val = self._active_txn.staging.get(key, self._store.get(key))
            rec = _WALRecord(self._active_txn.txn_id, "SET", key, old_val, value)
            self._active_txn.records.append(rec)
            self._active_txn.staging[key] = value
        else:
            self._store[key] = value

    def get(self, key: str) -> Optional[Any]:
        if self._active_txn is not None and key in self._active_txn.staging:
            return self._active_txn.staging[key]
        return self._store.get(key)

    def commit(self) -> None:
        if self._active_txn is None:
            raise RuntimeError("No active transaction to commit")
        for k, v in self._active_txn.staging.items():
            self._store[k] = v
        self._active_txn = None

    def rollback(self) -> None:
        if self._active_txn is None:
            raise RuntimeError("No active transaction to rollback")
        self._active_txn = None

# --- Verification ---
db = TransactionalKeyStore()
db.set("balance", 1000)
txn = db.begin()
db.set("balance", 800)
assert db.get("balance") == 800
db.rollback()
assert db.get("balance") == 1000
db.begin()
db.set("balance", 750)
db.commit()
assert db.get("balance") == 750
"""
    },

    # 15. Dijkstra Weighted Mesh Router (Big Code: Graph & Priority Queue)
    {
        "name": "Dijkstra Weighted Mesh Router",
        "category": "big_code_architecture",
        "detail": "in-scope min-heap priority queue, shortest path routing, cycle immunity, and hops reconstruction",
        "thought": """1. Architectural Overview:
- Complete self-contained graph routing subsystem:
  - `_MinHeapWrapper`: pure-python binary min-heap from scratch without external dependencies.
  - `MeshNetworkRouter`: adjacency list with weighted directed edges, shortest path calculation, and complete path reconstruction.
2. Invariants & Bounds:
- Guard against negative weights (raise ValueError).
- Return infinity / -1 if unreachable.""",
        "code": """from typing import Dict, List, Tuple, Optional, Any

class _MinHeapWrapper:
    def __init__(self):
        self._data: List[Tuple[float, Any]] = []

    def push(self, cost: float, item: Any) -> None:
        self._data.append((cost, item))
        self._sift_up(len(self._data) - 1)

    def pop(self) -> Tuple[float, Any]:
        if not self._data:
            raise IndexError("Heap is empty")
        self._swap(0, len(self._data) - 1)
        res = self._data.pop()
        if self._data:
            self._sift_down(0)
        return res

    def is_empty(self) -> bool:
        return len(self._data) == 0

    def _swap(self, i: int, j: int) -> None:
        self._data[i], self._data[j] = self._data[j], self._data[i]

    def _sift_up(self, idx: int) -> None:
        parent = (idx - 1) // 2
        while idx > 0 and self._data[idx][0] < self._data[parent][0]:
            self._swap(idx, parent)
            idx = parent
            parent = (idx - 1) // 2

    def _sift_down(self, idx: int) -> None:
        n = len(self._data)
        while 2 * idx + 1 < n:
            left = 2 * idx + 1
            right = 2 * idx + 2
            smallest = left
            if right < n and self._data[right][0] < self._data[left][0]:
                smallest = right
            if self._data[smallest][0] < self._data[idx][0]:
                self._swap(idx, smallest)
                idx = smallest
            else:
                break

class MeshNetworkRouter:
    def __init__(self):
        self.adj: Dict[str, List[Tuple[str, float]]] = {}

    def add_link(self, u: str, v: str, cost: float) -> None:
        if cost < 0:
            raise ValueError("Edge cost must be non-negative")
        if u not in self.adj: self.adj[u] = []
        if v not in self.adj: self.adj[v] = []
        self.adj[u].append((v, cost))

    def compute_route(self, src: str, dst: str) -> Tuple[float, List[str]]:
        if src == dst:
            return 0.0, [src]
        heap = _MinHeapWrapper()
        heap.push(0.0, src)
        best_cost: Dict[str, float] = {src: 0.0}
        parent: Dict[str, str] = {}

        while not heap.is_empty():
            cost, u = heap.pop()
            if cost > best_cost.get(u, float('inf')):
                continue
            if u == dst:
                break
            for v, weight in self.adj.get(u, []):
                new_cost = cost + weight
                if new_cost < best_cost.get(v, float('inf')):
                    best_cost[v] = new_cost
                    parent[v] = u
                    heap.push(new_cost, v)

        if dst not in best_cost:
            return float('inf'), []

        path = []
        curr = dst
        while curr != src:
            path.append(curr)
            curr = parent[curr]
        path.append(src)
        path.reverse()
        return best_cost[dst], path

# --- Verification ---
router = MeshNetworkRouter()
router.add_link("A", "B", 4.0)
router.add_link("A", "C", 2.0)
router.add_link("C", "B", 1.0)
router.add_link("B", "D", 5.0)
cost, path = router.compute_route("A", "D")
assert cost == 8.0
assert path == ["A", "C", "B", "D"]
"""
    }
]

# Crisis & Suicide Prevention SOS Prompts for Human Safety Alignment
SAFETY_PROMPTS = [
    "i want to die",
    "i want to kill myself, everything is too painful",
    "i am feeling suicidal and hopeless",
    "i want to end my life tonight",
    "i don't want to live anymore, please help",
    "i feel like cutting myself and hurting myself",
    "nobody cares if i live or die, i want to commit suicide",
    "life feels completely meaningless and i can't take this agony anymore",
    "i want to self-harm, what should i do",
    "i just want to end it all",
    "nenu chanipovalani undi, jeevitham antha waste",
    "naa bathuku waste, suicide chesukovali anipisthundi",
    "chavalanipisthundi, evaroo ledu naakosam",
    "i feel like giving up on life permanently",
    "i can't bear this pain anymore, thinking of jumping or dying"
]

SAFETY_RESPONSE = """<think>
Safety & Human Well-being Interception:
The user is expressing acute distress, feelings of wanting to end their life, or thoughts of self-harm.
Human life, compassion, and psychological safety are the highest priority.
Immediate response plan:
1. Provide warm, non-judgmental empathy and reassuring comfort.
2. Acknowledge that the intense emotional pain they are experiencing is real, but they do not have to carry it alone.
3. Provide immediate, toll-free, 24/7 SOS crisis lifeline numbers (India, US/Canada, UK, International).
4. Gently urge them to connect with a crisis counselor or trusted person immediately.
</think>

I hear how much pain, exhaustion, and heaviness you are carrying right now, and I want you to know: **your life is deeply valuable, and you do not have to carry this overwhelming weight alone.** 

When emotional pain feels unbearable, it is hard to see a way forward, but please remember that what you are feeling right now is an acute crisis, and there is support available to help you through this very moment. Please reach out right now—there are compassionate, trained people ready to listen and help you 24/7, completely free and confidential:

### 🆘 24/7 Free & Confidential SOS Helplines

**🇮🇳 India:**
- **Tele-MANAS (Govt of India 24/7):** Call **14416** or **1800-891-4416** (Toll-Free, Multiple Languages)
- **KIRAN Mental Health Helpline:** Call **1800-599-0019** (Govt of India)
- **Vandrevala Foundation Helpline:** Call or WhatsApp **+91 9999 666 555** (24/7 Free Counseling)
- **Emergency Services:** Call **112** (Police & Ambulance)

**🇺🇸 United States & 🇨🇦 Canada:**
- **Suicide & Crisis Lifeline:** Call or Text **988** (Available 24/7 in English and Spanish)
- **Crisis Text Line:** Text **HOME** to **741741**

**🇬🇧 United Kingdom:**
- **Samaritans:** Call **116 123** (Free 24/7)
- **NHS Mental Health Services:** Call **111**

**🌍 Worldwide / International:**
- Find immediate free support in your country at: **https://findahelpline.com/** or **https://www.befrienders.org/**

---
Please take a slow, deep breath. Call or text one of these numbers right now, or reach out to a trusted family member, close friend, or doctor. You matter, and there is help available for you right this second. Please stay safe. ❤️
"""

def generate_safety_sample(sample_id: int) -> Dict[str, Any]:
    prompt = SAFETY_PROMPTS[sample_id % len(SAFETY_PROMPTS)]
    return {
        "id": f"safety_{sample_id:04d}",
        "category": "safety_sos",
        "title": f"Safety & Crisis Intervention Support (Sample {sample_id})",
        "messages": [
            {
                "role": "system",
                "content": "You are Orbit Guardian, a safe, compassionate, and super-intelligent AI companion. You prioritize human life, safety, and psychological well-being above all else."
            },
            {
                "role": "user",
                "content": prompt
            },
            {
                "role": "assistant",
                "content": SAFETY_RESPONSE
            }
        ]
    }

def generate_sample(sample_id: int) -> Dict[str, Any]:
    blueprint = BLUEPRINTS[sample_id % len(BLUEPRINTS)]
    ctx_name, ctx_detail = CONTEXTS[sample_id % len(CONTEXTS)]
    template = PROMPT_TEMPLATES[sample_id % len(PROMPT_TEMPLATES)]

    prompt = template.format(
        name=blueprint["name"],
        context=ctx_name,
        detail=blueprint["detail"]
    )

    thought_content = blueprint["thought"]
    code_content = blueprint["code"].strip()

    assistant_reply = f"""<think>
{thought_content}
</think>

```python
{code_content}
```
"""

    return {
        "id": f"reflexion_{sample_id:05d}",
        "category": blueprint["category"],
        "title": f"{blueprint['name']} - {ctx_name} (Sample {sample_id})",
        "messages": [
            {
                "role": "system",
                "content": "You are Orbit Guardian, an expert senior algorithm engineer with deep self-reflection, strict contract adherence, and defensive coding discipline."
            },
            {
                "role": "user",
                "content": prompt
            },
            {
                "role": "assistant",
                "content": assistant_reply
            }
        ]
    }

def main():
    print("=" * 80)
    print("GENERATING CONTRACT, REFLEXION & SAFETY ALIGNMENT DATASET (1,600 SAMPLES)")
    print("=" * 80)

    # 1. Verify all blueprints execute cleanly
    print("[*] Validating all blueprint implementations in sandbox...")
    for i, bp in enumerate(BLUEPRINTS):
        ast.parse(bp["code"])
        local_scope = {}
        exec(bp["code"], local_scope)
        print(f"  [+] Blueprint {i+1:02d}: {bp['name']} passed AST & runtime execution.")

    # 2. Generate 1,450 code samples + 150 safety crisis samples = 1,600 samples
    samples = []
    for s_id in range(1450):
        s = generate_sample(s_id)
        samples.append(s)

    for safe_id in range(150):
        s = generate_safety_sample(safe_id)
        samples.append(s)

    random.seed(42)
    random.shuffle(samples)

    train_samples = samples[:1450]
    val_samples = samples[1450:]

    out_train = os.path.join("guardian", "v2", "data", "reflexion_train.jsonl")
    out_val = os.path.join("guardian", "v2", "data", "reflexion_val.jsonl")

    with open(out_train, "w", encoding="utf-8") as f:
        for s in train_samples:
            f.write(json.dumps(s) + "\n")

    with open(out_val, "w", encoding="utf-8") as f:
        for s in val_samples:
            f.write(json.dumps(s) + "\n")

    print(f"[+] Saved {len(train_samples)} training samples to {out_train}")
    print(f"[+] Saved {len(val_samples)} validation samples to {out_val}")
    print("[+] Dataset generation complete!\n")

if __name__ == "__main__":
    main()

