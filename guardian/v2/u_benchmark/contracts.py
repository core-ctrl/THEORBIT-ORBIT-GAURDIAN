"""
Suite U: The Autonomous Self-Thinking & Reflexion Engineering Benchmark
10 Brand New Diverse Systems & Algorithmic Problems (U1 - U10)
"""

BENCHMARK_SUITE_U = {
    "U1": {
        "id": "U1",
        "title": "Deadlock Detector (Wait-For Graph)",
        "difficulty": "Medium",
        "signature": "class DeadlockDetector:\n    def __init__(self):\n    def request(self, txn_id: str, res_id: str) -> bool:\n    def release(self, txn_id: str, res_id: str) -> None:\n    def check_deadlock(self) -> list:",
        "contract": "Implement DeadlockDetector. Maintains resource allocations and wait-for dependencies. If a cycle forms in the wait-for graph, check_deadlock() returns the list of transaction IDs involved in the deadlock cycle. If no deadlock, returns empty list. Releasing a resource clears held allocation and grants to first waiter.",
    },
    "U2": {
        "id": "U2",
        "title": "Sliding Window Rate Limiter",
        "difficulty": "Easier",
        "signature": "class SlidingWindowLimiter:\n    def __init__(self, window_sec: float, max_requests: int, clock=None):\n    def allow(self, key: str) -> bool:",
        "contract": "Implement SlidingWindowLimiter(window_sec, max_requests, clock). Maintains precise microsecond timestamps per key. Evicts timestamps older than current_time - window_sec. Returns True if requests in window < max_requests, else False. clock is callable returning float seconds (defaults to time.time).",
    },
    "U3": {
        "id": "U3",
        "title": "Merkle Tree & Inclusion Proof Verifier",
        "difficulty": "Medium",
        "signature": "class MerkleTree:\n    def __init__(self, blocks: list[bytes]):\n    def get_root(self) -> str:\n    def get_proof(self, index: int) -> list[tuple[str, str]]:\n    @staticmethod\n    def verify_proof(leaf: bytes, proof: list, root: str) -> bool:",
        "contract": "Implement MerkleTree using SHA-256. Handles odd number of blocks by duplicating the last block. get_proof returns list of (direction, hash) where direction is 'left' or 'right'. verify_proof re-hashes leaf with proof hashes and compares with root in constant time.",
    },
    "U4": {
        "id": "U4",
        "title": "Inverted Full-Text Index with Boolean Search",
        "difficulty": "Medium",
        "signature": "class InvertedIndex:\n    def __init__(self):\n    def add_doc(self, doc_id: int, text: str) -> None:\n    def search(self, query: str) -> list[int]:",
        "contract": "Implement InvertedIndex supporting lowercase tokenization. search(query) supports boolean AND, OR, and NOT (e.g. 'python AND database NOT slow'). Returns list of matching doc_ids sorted ascending. Empty query returns empty list.",
    },
    "U5": {
        "id": "U5",
        "title": "Prefix Trie with Wildcard Search & Autocomplete",
        "difficulty": "Easier",
        "signature": "class AutocompleteTrie:\n    def __init__(self):\n    def insert(self, word: str, weight: int) -> None:\n    def search_wildcard(self, pattern: str) -> list[str]:\n    def autocomplete(self, prefix: str, k: int = 3) -> list[str]:",
        "contract": "Implement AutocompleteTrie. insert associates word with integer weight. search_wildcard(pattern) matches '.' as any single char. autocomplete(prefix, k) returns top-k words matching prefix sorted by descending weight.",
    },
    "U6": {
        "id": "U6",
        "title": "Circular Ring Buffer",
        "difficulty": "Easier",
        "signature": "class CircularBuffer:\n    def __init__(self, capacity: int):\n    def push(self, item) -> bool:\n    def pop(self):\n    def peek(self):\n    def is_empty(self) -> bool:\n    def is_full(self) -> bool:",
        "contract": "Implement CircularBuffer(capacity) with static list and head/tail pointers. push adds item, returning True, or False if buffer is full. pop removes and returns oldest item, or None if empty. peek views oldest item without removing. Capacity must be > 0.",
    },
    "U7": {
        "id": "U7",
        "title": "Negative Cycle Detector (Bellman-Ford)",
        "difficulty": "Hard",
        "signature": "def find_negative_cycle(n: int, edges: list[tuple[int, int, float]]) -> list[int]:",
        "contract": "Implement find_negative_cycle(n, edges) where edges are (u, v, weight). If a negative weight cycle exists reachable from any node, returns the exact sequence of vertices forming the cycle (e.g. [1, 2, 3, 1]). If no negative cycle, returns empty list.",
    },
    "U8": {
        "id": "U8",
        "title": "Semantic Version Range Matcher",
        "difficulty": "Medium",
        "signature": "def semver_satisfies(version: str, range_spec: str) -> bool:",
        "contract": "Implement semver_satisfies(version, range_spec) -> bool. Parses MAJOR.MINOR.PATCH versions. Supports exact '1.2.3', caret '^1.2.3' (allows minor/patch bumps without major bump), tilde '~1.2.3' (allows patch bumps only), and inequality ranges like '>=1.0.0 <2.0.0'.",
    },
    "U9": {
        "id": "U9",
        "title": "Event Emitter with Wildcard Subscriptions",
        "difficulty": "Easier",
        "signature": "class EventEmitter:\n    def __init__(self):\n    def on(self, event: str, listener) -> None:\n    def once(self, event: str, listener) -> None:\n    def off(self, event: str, listener) -> None:\n    def emit(self, event: str, *args, **kwargs) -> int:",
        "contract": "Implement EventEmitter. emit calls all registered listeners in registration order and returns count of listeners invoked. once listeners unregister after single invocation. Wildcard event patterns like 'user.*' match 'user.login' and 'user.logout'.",
    },
    "U10": {
        "id": "U10",
        "title": "Variable-Byte (VByte) Integer Compression",
        "difficulty": "Hard",
        "signature": "def encode_vbyte(numbers: list[int]) -> bytes:\ndef decode_vbyte(data: bytes) -> list[int]:",
        "contract": "Implement encode_vbyte(numbers) -> bytes and decode_vbyte(data) -> list[int] using 7-bit variable-byte integer encoding with MSB continuation bit (high bit = 1 indicates last byte of number). Handles integers 0 up to 2^63 - 1. Round trip decode(encode(nums)) == nums must be identical.",
    }
}
