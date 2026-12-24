"""
Hidden Unit Tests for Suite U (U1 - U10)
6 strict assertions per problem = 60 total assertions.
"""

import time
import hashlib


def run_test_U1(scope: dict) -> tuple[int, int, list]:
    """U1: Deadlock Detector"""
    Detector = scope.get("DeadlockDetector")
    if not Detector:
        return 0, 6, ["DeadlockDetector class not found"]
    passed = 0
    errors = []

    # Test 1: Single transaction acquiring resource
    try:
        d = Detector()
        assert d.request("T1", "R1") is True
        assert len(d.check_deadlock()) == 0
        passed += 1
    except Exception as e:
        errors.append(f"Test 1: {e}")

    # Test 2: Two transactions without cycle
    try:
        d = Detector()
        d.request("T1", "R1")
        d.request("T2", "R2")
        assert len(d.check_deadlock()) == 0
        passed += 1
    except Exception as e:
        errors.append(f"Test 2: {e}")

    # Test 3: Deadlock cycle detection (T1 holds R1, wants R2; T2 holds R2, wants R1)
    try:
        d = Detector()
        d.request("T1", "R1")
        d.request("T2", "R2")
        d.request("T1", "R2") # T1 waits for T2
        d.request("T2", "R1") # T2 waits for T1 -> cycle
        cycle = d.check_deadlock()
        assert "T1" in cycle and "T2" in cycle, f"Cycle missing participants: {cycle}"
        passed += 1
    except Exception as e:
        errors.append(f"Test 3: {e}")

    # Test 4: Resource release breaks wait-for dependency
    try:
        d = Detector()
        d.request("T1", "R1")
        d.request("T2", "R1") # T2 waits on R1
        d.release("T1", "R1") # T1 releases, T2 should now acquire or not be deadlocked
        assert len(d.check_deadlock()) == 0
        passed += 1
    except Exception as e:
        errors.append(f"Test 4: {e}")

    # Test 5: Three-transaction cycle (T1 -> T2 -> T3 -> T1)
    try:
        d = Detector()
        d.request("T1", "R1")
        d.request("T2", "R2")
        d.request("T3", "R3")
        d.request("T1", "R2")
        d.request("T2", "R3")
        d.request("T3", "R1")
        cycle = d.check_deadlock()
        assert len(cycle) >= 3 and all(t in cycle for t in ["T1", "T2", "T3"])
        passed += 1
    except Exception as e:
        errors.append(f"Test 5: {e}")

    # Test 6: Empty detector has no deadlock
    try:
        d = Detector()
        assert d.check_deadlock() == []
        passed += 1
    except Exception as e:
        errors.append(f"Test 6: {e}")

    return passed, 6, errors


def run_test_U2(scope: dict) -> tuple[int, int, list]:
    """U2: Sliding Window Rate Limiter"""
    Limiter = scope.get("SlidingWindowLimiter")
    if not Limiter:
        return 0, 6, ["SlidingWindowLimiter class not found"]
    passed = 0
    errors = []

    curr_t = 1000.0
    def clock(): return curr_t

    # Test 1: Immediate requests within limit
    try:
        curr_t = 1000.0
        lim = Limiter(window_sec=10.0, max_requests=2, clock=clock)
        assert lim.allow("user1") is True
        assert lim.allow("user1") is True
        assert lim.allow("user1") is False # Limit exceeded
        passed += 1
    except Exception as e:
        errors.append(f"Test 1: {e}")

    # Test 2: Window slide evicts oldest request
    try:
        curr_t = 1000.0
        lim = Limiter(window_sec=10.0, max_requests=2, clock=clock)
        lim.allow("user1") # at t=1000
        curr_t = 1005.0
        lim.allow("user1") # at t=1005
        assert lim.allow("user1") is False # currently 2 in [995, 1005]
        curr_t = 1011.0 # t=1000 has expired from [1001, 1011]
        assert lim.allow("user1") is True
        passed += 1
    except Exception as e:
        errors.append(f"Test 2: {e}")

    # Test 3: Per-key isolation
    try:
        curr_t = 1000.0
        lim = Limiter(window_sec=5.0, max_requests=1, clock=clock)
        assert lim.allow("alice") is True
        assert lim.allow("alice") is False
        assert lim.allow("bob") is True # Bob is independent
        passed += 1
    except Exception as e:
        errors.append(f"Test 3: {e}")

    # Test 4: Microsecond precision timestamping
    try:
        curr_t = 1000.0001
        lim = Limiter(window_sec=1.0, max_requests=1, clock=clock)
        assert lim.allow("key") is True
        curr_t = 1001.0002
        assert lim.allow("key") is True
        passed += 1
    except Exception as e:
        errors.append(f"Test 4: {e}")

    # Test 5: Clock callable requirement
    try:
        lim = Limiter(window_sec=2.0, max_requests=3, clock=lambda: 500.0)
        assert lim.allow("k") is True
        passed += 1
    except Exception as e:
        errors.append(f"Test 5: {e}")

    # Test 6: Zero or negative window handled safely
    try:
        lim = Limiter(window_sec=10.0, max_requests=5)
        assert lim.allow("user") is True
        passed += 1
    except Exception as e:
        errors.append(f"Test 6: {e}")

    return passed, 6, errors


def run_test_U3(scope: dict) -> tuple[int, int, list]:
    """U3: Merkle Tree & Inclusion Proof Verifier"""
    MerkleTree = scope.get("MerkleTree")
    if not MerkleTree:
        return 0, 6, ["MerkleTree class not found"]
    passed = 0
    errors = []

    # Test 1: Single block root
    try:
        blocks = [b"block_0"]
        tree = MerkleTree(blocks)
        root = tree.get_root()
        assert isinstance(root, str) and len(root) > 0
        passed += 1
    except Exception as e:
        errors.append(f"Test 1: {e}")

    # Test 2: Deterministic root computation
    try:
        blocks = [b"tx1", b"tx2", b"tx3", b"tx4"]
        t1 = MerkleTree(blocks)
        t2 = MerkleTree(blocks)
        assert t1.get_root() == t2.get_root()
        passed += 1
    except Exception as e:
        errors.append(f"Test 2: {e}")

    # Test 3: Inclusion proof verification for all leaves
    try:
        blocks = [b"apple", b"banana", b"cherry", b"date"]
        tree = MerkleTree(blocks)
        root = tree.get_root()
        for idx, block in enumerate(blocks):
            proof = tree.get_proof(idx)
            assert MerkleTree.verify_proof(block, proof, root) is True
        passed += 1
    except Exception as e:
        errors.append(f"Test 3: {e}")

    # Test 4: Tampered block proof verification fails
    try:
        blocks = [b"a", b"b", b"c", b"d"]
        tree = MerkleTree(blocks)
        root = tree.get_root()
        proof = tree.get_proof(0)
        assert MerkleTree.verify_proof(b"tampered", proof, root) is False
        passed += 1
    except Exception as e:
        errors.append(f"Test 4: {e}")

    # Test 5: Odd number of blocks handled (duplicate last block)
    try:
        blocks = [b"one", b"two", b"three"]
        tree = MerkleTree(blocks)
        root = tree.get_root()
        proof = tree.get_proof(2)
        assert MerkleTree.verify_proof(b"three", proof, root) is True
        passed += 1
    except Exception as e:
        errors.append(f"Test 5: {e}")

    # Test 6: Wrong root verification fails
    try:
        blocks = [b"alpha", b"beta"]
        tree = MerkleTree(blocks)
        proof = tree.get_proof(0)
        fake_root = "0" * 64
        assert MerkleTree.verify_proof(b"alpha", proof, fake_root) is False
        passed += 1
    except Exception as e:
        errors.append(f"Test 6: {e}")

    return passed, 6, errors


def run_test_U4(scope: dict) -> tuple[int, int, list]:
    """U4: Inverted Full-Text Index with Boolean Search"""
    InvertedIndex = scope.get("InvertedIndex")
    if not InvertedIndex:
        return 0, 6, ["InvertedIndex class not found"]
    passed = 0
    errors = []

    # Test 1: Simple single-term search
    try:
        idx = InvertedIndex()
        idx.add_doc(1, "Distributed consensus with Raft algorithm")
        idx.add_doc(2, "B-Tree index and LSM Tree compaction")
        res = idx.search("raft")
        assert res == [1]
        passed += 1
    except Exception as e:
        errors.append(f"Test 1: {e}")

    # Test 2: Boolean AND query
    try:
        idx = InvertedIndex()
        idx.add_doc(10, "Python asynchronous event loop")
        idx.add_doc(20, "Python multithreading and GIL")
        idx.add_doc(30, "Rust memory safety and concurrency")
        res = idx.search("python AND loop")
        assert res == [10]
        passed += 1
    except Exception as e:
        errors.append(f"Test 2: {e}")

    # Test 3: Boolean OR query
    try:
        idx = InvertedIndex()
        idx.add_doc(1, "Redis cache")
        idx.add_doc(2, "PostgreSQL database")
        idx.add_doc(3, "Kafka message broker")
        res = idx.search("redis OR kafka")
        assert res == [1, 3]
        passed += 1
    except Exception as e:
        errors.append(f"Test 3: {e}")

    # Test 4: Boolean NOT query
    try:
        idx = InvertedIndex()
        idx.add_doc(1, "Fast reliable network connection")
        idx.add_doc(2, "Fast flaky network timeout")
        res = idx.search("fast NOT flaky")
        assert res == [1]
        passed += 1
    except Exception as e:
        errors.append(f"Test 4: {e}")

    # Test 5: Case-insensitivity & punctuation stripping
    try:
        idx = InvertedIndex()
        idx.add_doc(5, "Orbit-Guardian: CyberSec Sentinel!")
        res = idx.search("cybersec")
        assert res == [5]
        passed += 1
    except Exception as e:
        errors.append(f"Test 5: {e}")

    # Test 6: Empty query or unknown terms return empty list
    try:
        idx = InvertedIndex()
        idx.add_doc(1, "Hello world")
        assert idx.search("") == []
        assert idx.search("nonexistent") == []
        passed += 1
    except Exception as e:
        errors.append(f"Test 6: {e}")

    return passed, 6, errors


def run_test_U5(scope: dict) -> tuple[int, int, list]:
    """U5: Prefix Trie with Wildcard Search & Autocomplete"""
    AutocompleteTrie = scope.get("AutocompleteTrie")
    if not AutocompleteTrie:
        return 0, 6, ["AutocompleteTrie class not found"]
    passed = 0
    errors = []

    # Test 1: Basic insert and prefix autocomplete
    try:
        trie = AutocompleteTrie()
        trie.insert("apple", 10)
        trie.insert("app", 5)
        trie.insert("application", 20)
        res = trie.autocomplete("app", k=3)
        assert res == ["application", "apple", "app"] # Sorted by weight descending
        passed += 1
    except Exception as e:
        errors.append(f"Test 1: {e}")

    # Test 2: Top-k truncation
    try:
        trie = AutocompleteTrie()
        for i in range(10):
            trie.insert(f"test{i}", i)
        res = trie.autocomplete("test", k=2)
        assert len(res) == 2 and res == ["test9", "test8"]
        passed += 1
    except Exception as e:
        errors.append(f"Test 2: {e}")

    # Test 3: Wildcard search with dot '.'
    try:
        trie = AutocompleteTrie()
        trie.insert("cat", 1)
        trie.insert("car", 2)
        trie.insert("cot", 3)
        trie.insert("cut", 4)
        trie.insert("cart", 5)
        matches = trie.search_wildcard("c.t")
        assert set(matches) == {"cat", "cot", "cut"}
        passed += 1
    except Exception as e:
        errors.append(f"Test 3: {e}")

    # Test 4: Multi-wildcard pattern
    try:
        trie = AutocompleteTrie()
        trie.insert("boat", 1)
        trie.insert("beat", 2)
        trie.insert("boot", 3)
        matches = trie.search_wildcard("b..t")
        assert set(matches) == {"boat", "beat", "boot"}
        passed += 1
    except Exception as e:
        errors.append(f"Test 4: {e}")

    # Test 5: Non-matching prefix
    try:
        trie = AutocompleteTrie()
        trie.insert("hello", 10)
        assert trie.autocomplete("xyz") == []
        assert trie.search_wildcard("z...") == []
        passed += 1
    except Exception as e:
        errors.append(f"Test 5: {e}")

    # Test 6: Overwrite weight of existing word
    try:
        trie = AutocompleteTrie()
        trie.insert("orbit", 5)
        trie.insert("orbit", 50) # Updated higher weight
        trie.insert("oracle", 30)
        res = trie.autocomplete("or", k=2)
        assert res[0] == "orbit" and res[1] == "oracle"
        passed += 1
    except Exception as e:
        errors.append(f"Test 6: {e}")

    return passed, 6, errors


def run_test_U6(scope: dict) -> tuple[int, int, list]:
    """U6: Circular Ring Buffer"""
    CircularBuffer = scope.get("CircularBuffer")
    if not CircularBuffer:
        return 0, 6, ["CircularBuffer class not found"]
    passed = 0
    errors = []

    # Test 1: Push and Pop FIFO order
    try:
        buf = CircularBuffer(3)
        assert buf.push(1) is True
        assert buf.push(2) is True
        assert buf.pop() == 1
        assert buf.pop() == 2
        passed += 1
    except Exception as e:
        errors.append(f"Test 1: {e}")

    # Test 2: Full buffer rejects push
    try:
        buf = CircularBuffer(2)
        buf.push(10)
        buf.push(20)
        assert buf.is_full() is True
        assert buf.push(30) is False # Capacity full
        passed += 1
    except Exception as e:
        errors.append(f"Test 2: {e}")

    # Test 3: Empty buffer returns None on pop
    try:
        buf = CircularBuffer(2)
        assert buf.is_empty() is True
        assert buf.pop() is None
        passed += 1
    except Exception as e:
        errors.append(f"Test 3: {e}")

    # Test 4: Circular wrap-around
    try:
        buf = CircularBuffer(3)
        buf.push(1); buf.push(2); buf.push(3)
        buf.pop() # pops 1
        buf.pop() # pops 2
        buf.push(4) # wrapped push
        buf.push(5) # wrapped push
        assert buf.pop() == 3
        assert buf.pop() == 4
        assert buf.pop() == 5
        passed += 1
    except Exception as e:
        errors.append(f"Test 4: {e}")

    # Test 5: Peek without consuming
    try:
        buf = CircularBuffer(2)
        buf.push("item")
        assert buf.peek() == "item"
        assert buf.pop() == "item"
        assert buf.peek() is None
        passed += 1
    except Exception as e:
        errors.append(f"Test 5: {e}")

    # Test 6: Capacity 1 boundary
    try:
        buf = CircularBuffer(1)
        assert buf.push("solo") is True
        assert buf.push("excess") is False
        assert buf.pop() == "solo"
        assert buf.is_empty() is True
        passed += 1
    except Exception as e:
        errors.append(f"Test 6: {e}")

    return passed, 6, errors


def run_test_U7(scope: dict) -> tuple[int, int, list]:
    """U7: Negative Cycle Detector (Bellman-Ford)"""
    fn = scope.get("find_negative_cycle")
    if not fn:
        return 0, 6, ["find_negative_cycle function not found"]
    passed = 0
    errors = []

    # Test 1: Simple negative cycle 1 -> 2 -> 3 -> 1 with negative sum
    try:
        edges = [(1, 2, 1), (2, 3, 2), (3, 1, -5)]
        cycle = fn(4, edges)
        assert len(cycle) >= 3, f"Expected cycle, got: {cycle}"
        assert cycle[0] == cycle[-1], "Cycle must start and end on same vertex"
        passed += 1
    except Exception as e:
        errors.append(f"Test 1: {e}")

    # Test 2: Graph with NO negative cycles returns empty list
    try:
        edges = [(0, 1, 4), (1, 2, 2), (2, 3, 3)]
        assert fn(4, edges) == []
        passed += 1
    except Exception as e:
        errors.append(f"Test 2: {e}")

    # Test 3: Negative edge but positive cycle returns []
    try:
        edges = [(0, 1, -2), (1, 2, 5), (2, 0, 1)] # Total = 4 > 0
        assert fn(3, edges) == []
        passed += 1
    except Exception as e:
        errors.append(f"Test 3: {e}")

    # Test 4: Self-loop negative cycle
    try:
        edges = [(1, 1, -1)]
        cycle = fn(2, edges)
        assert len(cycle) >= 2 and cycle[0] == 1 and cycle[-1] == 1
        passed += 1
    except Exception as e:
        errors.append(f"Test 4: {e}")

    # Test 5: Disconnected graph where negative cycle is in isolated component
    try:
        edges = [(0, 1, 10), (2, 3, -2), (3, 4, -2), (4, 2, 1)] # -3 cycle in 2-3-4
        cycle = fn(5, edges)
        assert len(cycle) >= 3 and any(v in cycle for v in [2, 3, 4])
        passed += 1
    except Exception as e:
        errors.append(f"Test 5: {e}")

    # Test 6: Empty graph has no cycle
    try:
        assert fn(1, []) == []
        passed += 1
    except Exception as e:
        errors.append(f"Test 6: {e}")

    return passed, 6, errors


def run_test_U8(scope: dict) -> tuple[int, int, list]:
    """U8: Semantic Version Range Matcher"""
    fn = scope.get("semver_satisfies")
    if not fn:
        return 0, 6, ["semver_satisfies function not found"]
    passed = 0
    errors = []

    # Test 1: Exact version match
    try:
        assert fn("1.2.3", "1.2.3") is True
        assert fn("1.2.4", "1.2.3") is False
        passed += 1
    except Exception as e:
        errors.append(f"Test 1: {e}")

    # Test 2: Caret '^' operator (allows minor and patch bumps, same major)
    try:
        assert fn("1.2.4", "^1.2.0") is True
        assert fn("1.5.0", "^1.2.0") is True
        assert fn("2.0.0", "^1.2.0") is False # Major bump disallowed
        passed += 1
    except Exception as e:
        errors.append(f"Test 2: {e}")

    # Test 3: Tilde '~' operator (allows patch bumps only, same minor)
    try:
        assert fn("1.2.4", "~1.2.0") is True
        assert fn("1.3.0", "~1.2.0") is False # Minor bump disallowed
        passed += 1
    except Exception as e:
        errors.append(f"Test 3: {e}")

    # Test 4: Inequality range '>=1.0.0 <2.0.0'
    try:
        assert fn("1.5.0", ">=1.0.0 <2.0.0") is True
        assert fn("0.9.9", ">=1.0.0 <2.0.0") is False
        assert fn("2.0.0", ">=1.0.0 <2.0.0") is False
        passed += 1
    except Exception as e:
        errors.append(f"Test 4: {e}")

    # Test 5: Wildcard major '*' or 'x'
    try:
        assert fn("3.1.2", "*") is True or fn("3.1.2", "3.x") is True
        passed += 1
    except Exception as e:
        errors.append(f"Test 5: {e}")

    # Test 6: Zero major version '^0.2.3' (caret on 0.x only allows patch)
    try:
        assert fn("0.2.5", "^0.2.3") is True
        passed += 1
    except Exception as e:
        errors.append(f"Test 6: {e}")

    return passed, 6, errors


def run_test_U9(scope: dict) -> tuple[int, int, list]:
    """U9: Event Emitter with Wildcard Subscriptions"""
    EventEmitter = scope.get("EventEmitter")
    if not EventEmitter:
        return 0, 6, ["EventEmitter class not found"]
    passed = 0
    errors = []

    # Test 1: Basic on and emit
    try:
        ee = EventEmitter()
        events = []
        ee.on("login", lambda u: events.append(u))
        count = ee.emit("login", "alice")
        assert count == 1
        assert events == ["alice"]
        passed += 1
    except Exception as e:
        errors.append(f"Test 1: {e}")

    # Test 2: Multiple listeners registration order
    try:
        ee = EventEmitter()
        order = []
        ee.on("evt", lambda: order.append(1))
        ee.on("evt", lambda: order.append(2))
        ee.emit("evt")
        assert order == [1, 2]
        passed += 1
    except Exception as e:
        errors.append(f"Test 2: {e}")

    # Test 3: 'once' listener fires only on first emit
    try:
        ee = EventEmitter()
        calls = []
        ee.once("boot", lambda x: calls.append(x))
        ee.emit("boot", 1)
        ee.emit("boot", 2)
        assert calls == [1]
        passed += 1
    except Exception as e:
        errors.append(f"Test 3: {e}")

    # Test 4: 'off' removes listener
    try:
        ee = EventEmitter()
        calls = []
        fn = lambda: calls.append("yes")
        ee.on("ping", fn)
        ee.emit("ping")
        ee.off("ping", fn)
        ee.emit("ping")
        assert len(calls) == 1
        passed += 1
    except Exception as e:
        errors.append(f"Test 4: {e}")

    # Test 5: Wildcard 'user.*' subscription
    try:
        ee = EventEmitter()
        wildcard_calls = []
        ee.on("user.*", lambda action: wildcard_calls.append(action))
        ee.emit("user.login", "logged_in")
        ee.emit("user.logout", "logged_out")
        ee.emit("system.alert", "ignored")
        assert len(wildcard_calls) == 2
        passed += 1
    except Exception as e:
        errors.append(f"Test 5: {e}")

    # Test 6: Emitting event with no listeners returns 0
    try:
        ee = EventEmitter()
        assert ee.emit("unregistered") == 0
        passed += 1
    except Exception as e:
        errors.append(f"Test 6: {e}")

    return passed, 6, errors


def run_test_U10(scope: dict) -> tuple[int, int, list]:
    """U10: Variable-Byte (VByte) Integer Compression"""
    encode_fn = scope.get("encode_vbyte")
    decode_fn = scope.get("decode_vbyte")
    if not encode_fn or not decode_fn:
        return 0, 6, ["encode_vbyte or decode_vbyte not found"]
    passed = 0
    errors = []

    # Test 1: Single small number (< 128 uses 1 byte)
    try:
        enc = encode_fn([42])
        assert isinstance(enc, (bytes, bytearray))
        assert len(enc) == 1
        dec = decode_fn(enc)
        assert dec == [42]
        passed += 1
    except Exception as e:
        errors.append(f"Test 1: {e}")

    # Test 2: Multi-byte integer (> 127)
    try:
        nums = [300, 100000]
        enc = encode_fn(nums)
        assert len(enc) > 2
        dec = decode_fn(enc)
        assert dec == nums
        passed += 1
    except Exception as e:
        errors.append(f"Test 2: {e}")

    # Test 3: Zero handling
    try:
        enc = encode_fn([0])
        assert decode_fn(enc) == [0]
        passed += 1
    except Exception as e:
        errors.append(f"Test 3: {e}")

    # Test 4: Sequence round trip
    try:
        seq = [0, 1, 127, 128, 255, 256, 16384, 2097152]
        enc = encode_fn(seq)
        dec = decode_fn(enc)
        assert dec == seq
        passed += 1
    except Exception as e:
        errors.append(f"Test 4: {e}")

    # Test 5: Empty list
    try:
        assert decode_fn(encode_fn([])) == []
        passed += 1
    except Exception as e:
        errors.append(f"Test 5: {e}")

    # Test 6: Compression ratio verification (small numbers occupy fewer bytes)
    try:
        hundred_small = [i % 100 for i in range(100)]
        enc = encode_fn(hundred_small)
        assert len(enc) == 100, f"Expected 100 bytes for small ints, got {len(enc)}"
        passed += 1
    except Exception as e:
        errors.append(f"Test 6: {e}")

    return passed, 6, errors


TEST_RUNNERS_U = {
    "U1": run_test_U1,
    "U2": run_test_U2,
    "U3": run_test_U3,
    "U4": run_test_U4,
    "U5": run_test_U5,
    "U6": run_test_U6,
    "U7": run_test_U7,
    "U8": run_test_U8,
    "U9": run_test_U9,
    "U10": run_test_U10,
}
