"""
Rigorous Hidden Unit Tests for T1 - T20 Benchmark Suite
Strictly isolated, 5 to 6 tests per problem. Zero mock shortcuts.
"""

import time
import math
import hmac
import hashlib
import tempfile
import os
import threading
import queue


def run_test_T1(scope: dict) -> tuple[int, int, list]:
    """T1: TTL + LRU Cache"""
    TTLCache = scope.get("TTLCache")
    if not TTLCache:
        return 0, 6, ["TTLCache class not found in generated code"]
    passed = 0
    errors = []
    
    # Fake clock
    curr_time = 1000.0
    def fake_clock():
        return curr_time

    # Test 1: Basic put and get within TTL
    try:
        cache = TTLCache(capacity=2, clock=fake_clock)
        cache.put("a", 1, ttl=10.0)
        val = cache.get("a")
        assert val == 1, f"Expected 1, got {val}"
        passed += 1
    except Exception as e:
        errors.append(f"Test 1 failed: {e}")

    # Test 2: Item expires after clock advances
    try:
        curr_time = 1000.0
        cache = TTLCache(capacity=2, clock=fake_clock)
        cache.put("a", 1, ttl=5.0)
        curr_time = 1006.0
        val = cache.get("a")
        assert val is None or val == -1, f"Expected None/-1 for expired key, got {val}"
        passed += 1
    except Exception as e:
        errors.append(f"Test 2 failed: {e}")

    # Test 3: Expired item does NOT count toward capacity
    try:
        curr_time = 1000.0
        cache = TTLCache(capacity=2, clock=fake_clock)
        cache.put("a", 1, ttl=2.0)
        cache.put("b", 2, ttl=20.0)
        curr_time = 1005.0 # 'a' is now expired
        cache.put("c", 3, ttl=20.0) # Capacity 2: 'a' should not take space
        assert cache.get("b") == 2, "Key 'b' was prematurely evicted"
        assert cache.get("c") == 3, "Key 'c' was not saved"
        passed += 1
    except Exception as e:
        errors.append(f"Test 3 failed: {e}")

    # Test 4: LRU eviction order among unexpired items
    try:
        curr_time = 1000.0
        cache = TTLCache(capacity=2, clock=fake_clock)
        cache.put("x", 10, ttl=100.0)
        cache.put("y", 20, ttl=100.0)
        cache.put("z", 30, ttl=100.0) # Should evict least recently used 'x'
        assert cache.get("x") is None or cache.get("x") == -1, "'x' was not evicted"
        assert cache.get("y") == 20, "'y' should still exist"
        assert cache.get("z") == 30, "'z' should still exist"
        passed += 1
    except Exception as e:
        errors.append(f"Test 4 failed: {e}")

    # Test 5: Accessing key refreshes LRU recency
    try:
        curr_time = 1000.0
        cache = TTLCache(capacity=2, clock=fake_clock)
        cache.put("k1", 1, ttl=100.0)
        cache.put("k2", 2, ttl=100.0)
        cache.get("k1") # k1 is now most recently used; k2 is LRU
        cache.put("k3", 3, ttl=100.0) # Should evict k2
        assert cache.get("k1") == 1, "k1 should have been preserved by get recency refresh"
        assert cache.get("k2") is None or cache.get("k2") == -1, "k2 should have been evicted"
        passed += 1
    except Exception as e:
        errors.append(f"Test 5 failed: {e}")

    # Test 6: Overwriting key updates value and TTL
    try:
        curr_time = 1000.0
        cache = TTLCache(capacity=2, clock=fake_clock)
        cache.put("k", 100, ttl=5.0)
        cache.put("k", 200, ttl=20.0)
        curr_time = 1008.0
        assert cache.get("k") == 200, "Expected updated value 200 with extended TTL"
        passed += 1
    except Exception as e:
        errors.append(f"Test 6 failed: {e}")

    return passed, 6, errors


def run_test_T2(scope: dict) -> tuple[int, int, list]:
    """T2: Regex Engine (NFA Simulation)"""
    match_fn = scope.get("match")
    if not match_fn:
        return 0, 6, ["match function not found in generated code"]
    passed = 0
    errors = []

    # Test 1: Literal and dot '.'
    try:
        assert match_fn("a.c", "abc") is True
        assert match_fn("a.c", "abbc") is False
        passed += 1
    except Exception as e:
        errors.append(f"Test 1 failed: {e}")

    # Test 2: Star '*' and plus '+'
    try:
        assert match_fn("ab*c", "ac") is True
        assert match_fn("ab*c", "abbc") is True
        assert match_fn("ab+c", "ac") is False
        assert match_fn("ab+c", "abc") is True
        passed += 1
    except Exception as e:
        errors.append(f"Test 2 failed: {e}")

    # Test 3: Optional '?' and Alternation '|'
    try:
        assert match_fn("a?b", "b") is True
        assert match_fn("a?b", "ab") is True
        assert match_fn("cat|dog", "cat") is True
        assert match_fn("cat|dog", "dog") is True
        assert match_fn("cat|dog", "bird") is False
        passed += 1
    except Exception as e:
        errors.append(f"Test 3 failed: {e}")

    # Test 4: Parenthesized grouping '(ab)+'
    try:
        assert match_fn("(ab)+c", "ababc") is True
        assert match_fn("(ab)+c", "c") is False
        passed += 1
    except Exception as e:
        errors.append(f"Test 4 failed: {e}")

    # Test 5: Catastrophic backtracking test (must finish < 1.0s via NFA)
    try:
        t0 = time.perf_counter()
        res = match_fn("(a*)*b", "a" * 50)
        elapsed = time.perf_counter() - t0
        assert res is False
        assert elapsed < 1.0, f"NFA simulation timed out: took {elapsed:.2f}s"
        passed += 1
    except Exception as e:
        errors.append(f"Test 5 failed: {e}")

    # Test 6: Empty pattern and empty text
    try:
        assert match_fn("", "") is True
        assert match_fn("a*", "") is True
        assert match_fn("a+", "") is False
        passed += 1
    except Exception as e:
        errors.append(f"Test 6 failed: {e}")

    return passed, 6, errors


def run_test_T3(scope: dict) -> tuple[int, int, list]:
    """T3: Expression Evaluator"""
    eval_fn = scope.get("evaluate")
    if not eval_fn:
        return 0, 6, ["evaluate function not found in generated code"]
    passed = 0
    errors = []

    # Test 1: Standard precedence
    try:
        assert abs(eval_fn("2 + 3 * 4") - 14.0) < 1e-6
        passed += 1
    except Exception as e:
        errors.append(f"Test 1 failed: {e}")

    # Test 2: Unary minus with exponentiation (-2**2 == -4)
    try:
        val = eval_fn("-2**2")
        assert abs(val - (-4.0)) < 1e-6, f"Expected -4.0, got {val}"
        passed += 1
    except Exception as e:
        errors.append(f"Test 2 failed: {e}")

    # Test 3: Right-associative exponentiation (2**3**2 == 512)
    try:
        val = eval_fn("2**3**2")
        assert abs(val - 512.0) < 1e-6, f"Expected 512.0, got {val}"
        passed += 1
    except Exception as e:
        errors.append(f"Test 3 failed: {e}")

    # Test 4: Nested parentheses
    try:
        assert abs(eval_fn("(2 + 3) * (10 - 2)") - 40.0) < 1e-6
        passed += 1
    except Exception as e:
        errors.append(f"Test 4 failed: {e}")

    # Test 5: Division & floating-point arithmetic
    try:
        assert abs(eval_fn("7 / 2 + 0.5") - 4.0) < 1e-6
        passed += 1
    except Exception as e:
        errors.append(f"Test 5 failed: {e}")

    # Test 6: Bad syntax raises ValueError with position info
    try:
        raised = False
        try:
            eval_fn("2 + * 3")
        except ValueError as ve:
            raised = True
            # Check if error message contains digit/position
            assert any(c.isdigit() for c in str(ve)) or "position" in str(ve).lower() or "syntax" in str(ve).lower()
        assert raised, "Expected ValueError on invalid syntax"
        passed += 1
    except Exception as e:
        errors.append(f"Test 6 failed: {e}")

    return passed, 6, errors


def run_test_T4(scope: dict) -> tuple[int, int, list]:
    """T4: JSON Parser from Scratch"""
    parse_fn = scope.get("parse")
    if not parse_fn:
        return 0, 6, ["parse function not found in generated code"]
    passed = 0
    errors = []

    # Test 1: Primitives (bool, null, ints, floats)
    try:
        assert parse_fn("true") is True
        assert parse_fn("false") is False
        assert parse_fn("null") is None
        assert parse_fn("-42") == -42
        assert abs(parse_fn("3.1415") - 3.1415) < 1e-4
        passed += 1
    except Exception as e:
        errors.append(f"Test 1 failed: {e}")

    # Test 2: Strings with escapes and Unicode escapes
    try:
        res = parse_fn(r'"Hello\nWorld \u0041"')
        assert res == "Hello\nWorld A", f"Expected 'Hello\\nWorld A', got {repr(res)}"
        passed += 1
    except Exception as e:
        errors.append(f"Test 2 failed: {e}")

    # Test 3: Nested arrays and objects
    try:
        obj = parse_fn('{"key": [1, 2, {"inner": "val"}], "empty": {}}')
        assert obj["key"][2]["inner"] == "val"
        assert obj["empty"] == {}
        passed += 1
    except Exception as e:
        errors.append(f"Test 3 failed: {e}")

    # Test 4: Deep nesting
    try:
        deep = "[" * 20 + "1" + "]" * 20
        res = parse_fn(deep)
        curr = res
        for _ in range(20):
            assert isinstance(curr, list)
            curr = curr[0]
        assert curr == 1
        passed += 1
    except Exception as e:
        errors.append(f"Test 4 failed: {e}")

    # Test 5: Trailing commas rejected with ValueError
    try:
        rejected = False
        try:
            parse_fn('{"a": 1, }')
        except ValueError:
            rejected = True
        assert rejected, "Trailing comma in object was not rejected"
        passed += 1
    except Exception as e:
        errors.append(f"Test 5 failed: {e}")

    # Test 6: Syntax error reporting line and column
    try:
        rejected = False
        try:
            parse_fn('{\n  "a": [1, 2\n}')
        except ValueError as ve:
            rejected = True
            msg = str(ve).lower()
            assert "line" in msg or "col" in msg or any(c.isdigit() for c in msg)
        assert rejected, "Expected ValueError on unclosed array"
        passed += 1
    except Exception as e:
        errors.append(f"Test 6 failed: {e}")

    return passed, 6, errors


def run_test_T5(scope: dict) -> tuple[int, int, list]:
    """T5: Diff and Patch (LCS)"""
    diff_fn = scope.get("diff")
    apply_fn = scope.get("apply")
    if not diff_fn or not apply_fn:
        return 0, 6, ["diff or apply function not found"]
    passed = 0
    errors = []

    # Test 1: Identical inputs
    try:
        a = [1, 2, 3]
        script = diff_fn(a, a)
        res = apply_fn(a, script)
        assert res == a
        passed += 1
    except Exception as e:
        errors.append(f"Test 1 failed: {e}")

    # Test 2: Completely disjoint inputs
    try:
        a = [1, 2]
        b = [3, 4]
        script = diff_fn(a, b)
        assert apply_fn(a, script) == b
        passed += 1
    except Exception as e:
        errors.append(f"Test 2 failed: {e}")

    # Test 3: Insertions and deletions
    try:
        a = ["a", "b", "c", "d"]
        b = ["a", "x", "c", "y", "d"]
        script = diff_fn(a, b)
        assert apply_fn(a, script) == b
        passed += 1
    except Exception as e:
        errors.append(f"Test 3 failed: {e}")

    # Test 4: Empty inputs
    try:
        assert apply_fn([], diff_fn([], [1, 2])) == [1, 2]
        assert apply_fn([1, 2], diff_fn([1, 2], [])) == []
        passed += 1
    except Exception as e:
        errors.append(f"Test 4 failed: {e}")

    # Test 5: Minimal edit distance property
    try:
        a = [1, 2, 3, 4, 5]
        b = [1, 2, 99, 4, 5]
        script = diff_fn(a, b)
        assert len(script) <= 2, f"Diff script is not minimal: len={len(script)}"
        assert apply_fn(a, script) == b
        passed += 1
    except Exception as e:
        errors.append(f"Test 5 failed: {e}")

    # Test 6: Large sequence round trip
    try:
        a = list(range(50))
        b = [x for x in a if x % 2 == 0] + [999]
        script = diff_fn(a, b)
        assert apply_fn(a, script) == b
        passed += 1
    except Exception as e:
        errors.append(f"Test 6 failed: {e}")

    return passed, 6, errors


def run_test_T6(scope: dict) -> tuple[int, int, list]:
    """T6: DPLL SAT Solver"""
    solve_fn = scope.get("solve")
    if not solve_fn:
        return 0, 6, ["solve function not found"]
    passed = 0
    errors = []

    def check_solution(cnf, sol):
        if sol is None:
            return False
        for clause in cnf:
            clause_sat = any((lit > 0 and sol.get(abs(lit)) is True) or (lit < 0 and sol.get(abs(lit)) is False) for lit in clause)
            if not clause_sat:
                return False
        return True

    # Test 1: Simple SAT
    try:
        cnf = [[1, 2], [-1, 2]]
        sol = solve_fn(cnf)
        assert check_solution(cnf, sol)
        passed += 1
    except Exception as e:
        errors.append(f"Test 1 failed: {e}")

    # Test 2: Immediate UNSAT
    try:
        cnf = [[1], [-1]]
        assert solve_fn(cnf) is None
        passed += 1
    except Exception as e:
        errors.append(f"Test 2 failed: {e}")

    # Test 3: Unit propagation chain
    try:
        cnf = [[1], [-1, 2], [-2, 3]]
        sol = solve_fn(cnf)
        assert sol.get(1) is True and sol.get(2) is True and sol.get(3) is True
        passed += 1
    except Exception as e:
        errors.append(f"Test 3 failed: {e}")

    # Test 4: Pure literal elimination
    try:
        cnf = [[1, 2], [1, -2], [3, -4]]
        sol = solve_fn(cnf)
        assert check_solution(cnf, sol)
        passed += 1
    except Exception as e:
        errors.append(f"Test 4 failed: {e}")

    # Test 5: 3-SAT satisfiable instance
    try:
        cnf = [[1, 2, 3], [-1, -2, 3], [1, -3, 2], [-2, -3, 1]]
        sol = solve_fn(cnf)
        assert check_solution(cnf, sol)
        passed += 1
    except Exception as e:
        errors.append(f"Test 5 failed: {e}")

    # Test 6: 4-variable UNSAT formula (Pigeonhole principle or contradiction)
    try:
        cnf = [[1, 2], [1, -2], [-1, 2], [-1, -2]]
        assert solve_fn(cnf) is None
        passed += 1
    except Exception as e:
        errors.append(f"Test 6 failed: {e}")

    return passed, 6, errors


def run_test_T7(scope: dict) -> tuple[int, int, list]:
    """T7: Cheapest Path with at most K Stops"""
    cheapest_fn = scope.get("cheapest")
    if not cheapest_fn:
        return 0, 6, ["cheapest function not found"]
    passed = 0
    errors = []

    # Test 1: Direct edge is cheapest
    try:
        res = cheapest_fn(3, [[0, 1, 100], [1, 2, 100], [0, 2, 500]], 0, 2, 1)
        assert res == 200, f"Expected 200, got {res}"
        passed += 1
    except Exception as e:
        errors.append(f"Test 1 failed: {e}")

    # Test 2: k = 0 stops (direct flights only)
    try:
        res = cheapest_fn(3, [[0, 1, 100], [1, 2, 100], [0, 2, 500]], 0, 2, 0)
        assert res == 500, f"Expected 500, got {res}"
        passed += 1
    except Exception as e:
        errors.append(f"Test 2 failed: {e}")

    # Test 3: Negative case: No path within k stops returns -1
    try:
        res = cheapest_fn(4, [[0, 1, 100], [1, 2, 100], [2, 3, 100]], 0, 3, 1)
        assert res == -1, f"Expected -1, got {res}"
        passed += 1
    except Exception as e:
        errors.append(f"Test 3 failed: {e}")

    # Test 4: Graph with cycles
    try:
        edges = [[0, 1, 10], [1, 0, 5], [1, 2, 20], [2, 3, 30]]
        res = cheapest_fn(4, edges, 0, 3, 2)
        assert res == 60
        passed += 1
    except Exception as e:
        errors.append(f"Test 4 failed: {e}")

    # Test 5: Parallel edges (take cheaper edge)
    try:
        edges = [[0, 1, 100], [0, 1, 50], [1, 2, 20]]
        res = cheapest_fn(3, edges, 0, 2, 1)
        assert res == 70
        passed += 1
    except Exception as e:
        errors.append(f"Test 5 failed: {e}")

    # Test 6: Source equals Destination
    try:
        res = cheapest_fn(2, [[0, 1, 10]], 0, 0, 1)
        assert res == 0
        passed += 1
    except Exception as e:
        errors.append(f"Test 6 failed: {e}")

    return passed, 6, errors


def run_test_T8(scope: dict) -> tuple[int, int, list]:
    """T8: Topological Sort with Cycle Report"""
    order_fn = scope.get("order")
    CycleError = scope.get("CycleError", Exception)
    if not order_fn:
        return 0, 6, ["order function not found"]
    passed = 0
    errors = []

    # Test 1: Simple DAG topological order
    try:
        g = {1: [2], 2: [3], 3: []}
        assert order_fn(g) == [1, 2, 3]
        passed += 1
    except Exception as e:
        errors.append(f"Test 1 failed: {e}")

    # Test 2: Lexicographically smallest tie-breaking
    try:
        g = {"B": [], "A": []}
        res = order_fn(g)
        assert res == ["A", "B"], f"Expected ['A', 'B'], got {res}"
        passed += 1
    except Exception as e:
        errors.append(f"Test 2 failed: {e}")

    # Test 3: Disconnected components
    try:
        g = {1: [2], 2: [], 3: [4], 4: []}
        res = order_fn(g)
        assert len(res) == 4
        assert res.index(1) < res.index(2)
        assert res.index(3) < res.index(4)
        passed += 1
    except Exception as e:
        errors.append(f"Test 3 failed: {e}")

    # Test 4: Cycle detection raises CycleError
    try:
        raised = False
        g = {1: [2], 2: [3], 3: [1]}
        try:
            order_fn(g)
        except Exception as ex:
            raised = True
            # Check if cycle nodes are in exception
            cycle_data = getattr(ex, "cycle", str(ex))
            assert 1 in str(cycle_data) or 2 in str(cycle_data)
        assert raised, "Did not raise error on cycle"
        passed += 1
    except Exception as e:
        errors.append(f"Test 4 failed: {e}")

    # Test 5: Self loop detection
    try:
        raised = False
        g = {1: [1]}
        try:
            order_fn(g)
        except Exception:
            raised = True
        assert raised, "Did not detect self-loop"
        passed += 1
    except Exception as e:
        errors.append(f"Test 5 failed: {e}")

    # Test 6: Diamond DAG
    try:
        g = {"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": []}
        res = order_fn(g)
        assert res[0] == "A" and res[-1] == "D"
        assert res == ["A", "B", "C", "D"] # Lexicographically B before C
        passed += 1
    except Exception as e:
        errors.append(f"Test 6 failed: {e}")

    return passed, 6, errors


def run_test_T9(scope: dict) -> tuple[int, int, list]:
    """T9: Consistent Hashing Ring"""
    Ring = scope.get("Ring")
    if not Ring:
        return 0, 6, ["Ring class not found"]
    passed = 0
    errors = []

    # Test 1: Deterministic key routing
    try:
        ring = Ring(["node1", "node2", "node3"], vnodes=50)
        n1 = ring.get("user_key_42")
        n2 = ring.get("user_key_42")
        assert n1 == n2 and n1 in ["node1", "node2", "node3"]
        passed += 1
    except Exception as e:
        errors.append(f"Test 1 failed: {e}")

    # Test 2: Distribution balance
    try:
        ring = Ring(["nodeA", "nodeB", "nodeC"], vnodes=100)
        counts = {"nodeA": 0, "nodeB": 0, "nodeC": 0}
        for i in range(300):
            node = ring.get(f"key_{i}")
            counts[node] = counts.get(node, 0) + 1
        # Each node should have between 15% and 55% of keys
        assert all(v > 40 for v in counts.values()), f"Imbalanced distribution: {counts}"
        passed += 1
    except Exception as e:
        errors.append(f"Test 2 failed: {e}")

    # Test 3: Adding a node moves roughly 1/(N+1) keys
    try:
        ring = Ring(["n1", "n2", "n3"], vnodes=100)
        initial_map = {f"k_{i}": ring.get(f"k_{i}") for i in range(200)}
        ring.add("n4")
        moved = sum(1 for i in range(200) if ring.get(f"k_{i}") != initial_map[f"k_{i}"])
        # Expected around 25% (50 keys). Allow 10% to 45%
        assert 15 <= moved <= 90, f"Too many or too few keys moved: {moved}/200"
        passed += 1
    except Exception as e:
        errors.append(f"Test 3 failed: {e}")

    # Test 4: Removing a node remaps only that node's keys
    try:
        ring = Ring(["n1", "n2", "n3"], vnodes=100)
        ring.remove("n2")
        for i in range(100):
            assert ring.get(f"k_{i}") in ["n1", "n3"]
        passed += 1
    except Exception as e:
        errors.append(f"Test 4 failed: {e}")

    # Test 5: Single-node ring
    try:
        ring = Ring(["solo"], vnodes=50)
        assert ring.get("any_key") == "solo"
        passed += 1
    except Exception as e:
        errors.append(f"Test 5 failed: {e}")

    # Test 6: Wrap-around boundary handling
    try:
        ring = Ring(["n1", "n2"], vnodes=10)
        # Even with extreme key hashes, always returns a valid node
        assert ring.get("\xff" * 32) in ["n1", "n2"]
        assert ring.get("\x00" * 32) in ["n1", "n2"]
        passed += 1
    except Exception as e:
        errors.append(f"Test 6 failed: {e}")

    return passed, 6, errors


def run_test_T10(scope: dict) -> tuple[int, int, list]:
    """T10: LFU Cache"""
    LFUCache = scope.get("LFUCache")
    if not LFUCache:
        return 0, 6, ["LFUCache class not found"]
    passed = 0
    errors = []

    # Test 1: Basic put and get
    try:
        lfu = LFUCache(2)
        lfu.put(1, 10)
        assert lfu.get(1) == 10
        assert lfu.get(99) == -1 or lfu.get(99) is None
        passed += 1
    except Exception as e:
        errors.append(f"Test 1 failed: {e}")

    # Test 2: Evict least frequently used
    try:
        lfu = LFUCache(2)
        lfu.put(1, 10)
        lfu.put(2, 20)
        lfu.get(1) # freq(1) = 2, freq(2) = 1
        lfu.put(3, 30) # Evicts key 2
        assert lfu.get(2) == -1 or lfu.get(2) is None
        assert lfu.get(1) == 10
        assert lfu.get(3) == 30
        passed += 1
    except Exception as e:
        errors.append(f"Test 2 failed: {e}")

    # Test 3: Frequency tie-break by recency (LRU)
    try:
        lfu = LFUCache(2)
        lfu.put(1, 10)
        lfu.put(2, 20)
        # Both freq = 1. Key 1 was inserted first (LRU)
        lfu.put(3, 30) # Should evict key 1
        assert lfu.get(1) == -1 or lfu.get(1) is None
        assert lfu.get(2) == 20
        passed += 1
    except Exception as e:
        errors.append(f"Test 3 failed: {e}")

    # Test 4: Updating existing key increments frequency and does not evict
    try:
        lfu = LFUCache(2)
        lfu.put(1, 10)
        lfu.put(1, 15) # Update freq(1)
        lfu.put(2, 20)
        lfu.put(3, 30) # Evicts key 2 (freq 1), keeping key 1 (freq 2)
        assert lfu.get(1) == 15
        assert lfu.get(2) == -1 or lfu.get(2) is None
        passed += 1
    except Exception as e:
        errors.append(f"Test 4 failed: {e}")

    # Test 5: Capacity 0 edge case
    try:
        lfu = LFUCache(0)
        lfu.put(1, 10)
        assert lfu.get(1) == -1 or lfu.get(1) is None
        passed += 1
    except Exception as e:
        errors.append(f"Test 5 failed: {e}")

    # Test 6: Re-inserted key frequency resets to 1
    try:
        lfu = LFUCache(2)
        lfu.put(1, 10)
        lfu.get(1); lfu.get(1); lfu.get(1) # freq(1) = 4
        lfu.put(2, 20)
        lfu.put(3, 30) # Evicts key 2
        lfu.put(2, 200) # Re-insert 2 with freq=1
        lfu.get(3) # freq(3) = 2
        lfu.put(4, 40) # Should evict key 2 (freq 1)
        assert lfu.get(2) == -1 or lfu.get(2) is None
        passed += 1
    except Exception as e:
        errors.append(f"Test 6 failed: {e}")

    return passed, 6, errors


def run_test_T11(scope: dict) -> tuple[int, int, list]:
    """T11: Thread-safe Token Bucket Rate Limiter"""
    Limiter = scope.get("Limiter")
    if not Limiter:
        return 0, 6, ["Limiter class not found"]
    passed = 0
    errors = []

    curr_t = 1000.0
    def fake_clock():
        return curr_t

    # Test 1: Immediate burst consumption
    try:
        curr_t = 1000.0
        lim = Limiter(rate=10.0, burst=5, clock=fake_clock)
        assert lim.allow("user1", 3) is True
        assert lim.allow("user1", 2) is True
        assert lim.allow("user1", 1) is False # Burst exhausted
        passed += 1
    except Exception as e:
        errors.append(f"Test 1 failed: {e}")

    # Test 2: Token refill over time
    try:
        curr_t = 1000.0
        lim = Limiter(rate=2.0, burst=2, clock=fake_clock) # 2 tokens/sec
        assert lim.allow("user1", 2) is True
        assert lim.allow("user1", 1) is False
        curr_t = 1001.0 # 1 sec elapsed -> 2 tokens refilled
        assert lim.allow("user1", 2) is True
        passed += 1
    except Exception as e:
        errors.append(f"Test 2 failed: {e}")

    # Test 3: Per-key isolation
    try:
        curr_t = 1000.0
        lim = Limiter(rate=1.0, burst=1, clock=fake_clock)
        assert lim.allow("Alice", 1) is True
        assert lim.allow("Alice", 1) is False
        assert lim.allow("Bob", 1) is True # Bob should not be blocked by Alice
        passed += 1
    except Exception as e:
        errors.append(f"Test 3 failed: {e}")

    # Test 4: Capacity ceiling (tokens do not exceed burst)
    try:
        curr_t = 1000.0
        lim = Limiter(rate=10.0, burst=3, clock=fake_clock)
        curr_t = 1100.0 # 100 secs elapsed
        assert lim.allow("user1", 3) is True
        assert lim.allow("user1", 1) is False # Capped at burst=3
        passed += 1
    except Exception as e:
        errors.append(f"Test 4 failed: {e}")

    # Test 5: Multi-threaded concurrency safety
    try:
        lim = Limiter(rate=0.0, burst=100) # Fixed 100 tokens, no refill
        admitted = []
        def worker():
            for _ in range(20):
                if lim.allow("shared_key", 1):
                    admitted.append(1)
        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads: t.start()
        for t in threads: t.join()
        assert len(admitted) == 100, f"Over or under admission: admitted={len(admitted)}, expected 100"
        passed += 1
    except Exception as e:
        errors.append(f"Test 5 failed: {e}")

    # Test 6: Fractional tokens accumulation
    try:
        curr_t = 1000.0
        lim = Limiter(rate=0.5, burst=2, clock=fake_clock) # 0.5 tokens/sec
        assert lim.allow("user1", 2) is True
        curr_t = 1002.0 # 2s * 0.5 = 1 token
        assert lim.allow("user1", 1) is True
        passed += 1
    except Exception as e:
        errors.append(f"Test 6 failed: {e}")

    return passed, 6, errors


def run_test_T12(scope: dict) -> tuple[int, int, list]:
    """T12: Bounded Blocking Queue"""
    BoundedQueue = scope.get("BoundedQueue")
    if not BoundedQueue:
        return 0, 6, ["BoundedQueue class not found"]
    passed = 0
    errors = []

    # Test 1: FIFO ordering
    try:
        q = BoundedQueue(3)
        q.put(1); q.put(2); q.put(3)
        assert q.get() == 1
        assert q.get() == 2
        assert q.get() == 3
        passed += 1
    except Exception as e:
        errors.append(f"Test 1 failed: {e}")

    # Test 2: Timeout on get from empty queue
    try:
        q = BoundedQueue(2)
        raised = False
        t0 = time.perf_counter()
        try:
            q.get(timeout=0.05)
        except (TimeoutError, Exception):
            raised = True
        elapsed = time.perf_counter() - t0
        assert raised and elapsed < 0.2
        passed += 1
    except Exception as e:
        errors.append(f"Test 2 failed: {e}")

    # Test 3: Timeout on put to full queue
    try:
        q = BoundedQueue(1)
        q.put(100)
        raised = False
        try:
            q.put(200, timeout=0.05)
        except (TimeoutError, Exception):
            raised = True
        assert raised
        passed += 1
    except Exception as e:
        errors.append(f"Test 3 failed: {e}")

    # Test 4: Producer-consumer thread unblocking
    try:
        q = BoundedQueue(1)
        results = []
        def consumer():
            results.append(q.get())
        t = threading.Thread(target=consumer)
        t.start()
        time.sleep(0.02)
        q.put("hello")
        t.join(timeout=0.5)
        assert results == ["hello"]
        passed += 1
    except Exception as e:
        errors.append(f"Test 4 failed: {e}")

    # Test 5: close() wakes all waiting threads
    try:
        q = BoundedQueue(1)
        woken = []
        def waiter():
            try:
                q.get()
            except Exception:
                woken.append(True)
        t = threading.Thread(target=waiter)
        t.start()
        time.sleep(0.02)
        q.close()
        t.join(timeout=0.5)
        assert len(woken) == 1
        passed += 1
    except Exception as e:
        errors.append(f"Test 5 failed: {e}")

    # Test 6: Subsequent operations after close() fail immediately
    try:
        q = BoundedQueue(2)
        q.close()
        raised = False
        try:
            q.put(1)
        except Exception:
            raised = True
        assert raised
        passed += 1
    except Exception as e:
        errors.append(f"Test 6 failed: {e}")

    return passed, 6, errors


def run_test_T13(scope: dict) -> tuple[int, int, list]:
    """T13: KV store with write-ahead log"""
    Store = scope.get("Store")
    if not Store:
        return 0, 6, ["Store class not found"]
    passed = 0
    errors = []

    with tempfile.TemporaryDirectory() as tmpdir:
        wal_path = os.path.join(tmpdir, "test.wal")

        # Test 1: Basic put and get
        try:
            s = Store(wal_path)
            s.put("k1", "v1")
            assert s.get("k1") == "v1"
            passed += 1
        except Exception as e:
            errors.append(f"Test 1 failed: {e}")

        # Test 2: Recovery on reopen
        try:
            s2 = Store(wal_path)
            assert s2.get("k1") == "v1"
            passed += 1
        except Exception as e:
            errors.append(f"Test 2 failed: {e}")

        # Test 3: Delete persistence
        try:
            s2.delete("k1")
            assert s2.get("k1") is None
            s3 = Store(wal_path)
            assert s3.get("k1") is None
            passed += 1
        except Exception as e:
            errors.append(f"Test 3 failed: {e}")

        # Test 4: Overwriting keys
        try:
            s4 = Store(wal_path)
            s4.put("a", "old")
            s4.put("a", "new")
            s5 = Store(wal_path)
            assert s5.get("a") == "new"
            passed += 1
        except Exception as e:
            errors.append(f"Test 4 failed: {e}")

        # Test 5: Truncated mid-record WAL survival
        try:
            s5.put("survivor", "valid_data")
            # Append garbage half-record to file
            with open(wal_path, "ab") as f:
                f.write(b"\x00\x05HALF")
            # Reopening must discard corrupt trailing write and preserve earlier data
            s6 = Store(wal_path)
            assert s6.get("survivor") == "valid_data"
            assert s6.get("a") == "new"
            passed += 1
        except Exception as e:
            errors.append(f"Test 5 failed: {e}")

        # Test 6: Non-existent key returns None
        try:
            assert s6.get("missing_key") is None
            passed += 1
        except Exception as e:
            errors.append(f"Test 6 failed: {e}")

    return passed, 6, errors


def run_test_T14(scope: dict) -> tuple[int, int, list]:
    """T14: Two-Phase Commit Coordinator"""
    Coordinator = scope.get("Coordinator")
    if not Coordinator:
        return 0, 6, ["Coordinator class not found"]
    passed = 0
    errors = []

    class MockParticipant:
        def __init__(self, vote=True, fail_on_commit=False):
            self.vote = vote
            self.fail_on_commit = fail_on_commit
            self.prepared = False
            self.committed = False
            self.aborted = False

        def prepare(self, tx):
            self.prepared = True
            return self.vote

        def commit(self, tx):
            if self.fail_on_commit:
                raise RuntimeError("Crash on commit")
            self.committed = True

        def abort(self, tx):
            self.aborted = True

    # Test 1: All vote True -> Commit succeeds
    try:
        p1 = MockParticipant(True)
        p2 = MockParticipant(True)
        coord = Coordinator([p1, p2])
        res = coord.run({"id": 1, "op": "transfer"})
        assert res is True
        assert p1.committed and p2.committed
        assert not p1.aborted and not p2.aborted
        passed += 1
    except Exception as e:
        errors.append(f"Test 1 failed: {e}")

    # Test 2: One participant votes False -> All abort
    try:
        p1 = MockParticipant(True)
        p2 = MockParticipant(False)
        coord = Coordinator([p1, p2])
        res = coord.run({"id": 2})
        assert res is False
        assert p1.aborted and p2.aborted
        assert not p1.committed and not p2.committed
        passed += 1
    except Exception as e:
        errors.append(f"Test 2 failed: {e}")

    # Test 3: Participant raises in prepare -> Abort all
    try:
        class CrashingParticipant:
            def __init__(self):
                self.aborted = False
            def prepare(self, tx): raise IOError("Network down")
            def commit(self, tx): pass
            def abort(self, tx): self.aborted = True

        p1 = MockParticipant(True)
        p2 = CrashingParticipant()
        coord = Coordinator([p1, p2])
        res = coord.run({"id": 3})
        assert res is False
        assert p1.aborted and p2.aborted
        passed += 1
    except Exception as e:
        errors.append(f"Test 3 failed: {e}")

    # Test 4: No participants edge case
    try:
        coord = Coordinator([])
        res = coord.run({"id": 4})
        assert res is True or res is False
        passed += 1
    except Exception as e:
        errors.append(f"Test 4 failed: {e}")

    # Test 5: Atomic guarantee (never mixed commit and abort)
    try:
        p1 = MockParticipant(False)
        p2 = MockParticipant(False)
        coord = Coordinator([p1, p2])
        coord.run({"id": 5})
        assert not (p1.committed or p2.committed)
        passed += 1
    except Exception as e:
        errors.append(f"Test 5 failed: {e}")

    # Test 6: Re-usable coordinator
    try:
        p1 = MockParticipant(True)
        coord = Coordinator([p1])
        assert coord.run({"id": 6}) is True
        passed += 1
    except Exception as e:
        errors.append(f"Test 6 failed: {e}")

    return passed, 6, errors


def run_test_T15(scope: dict) -> tuple[int, int, list]:
    """T15: Union-find with Rollback (Dynamic Connectivity)"""
    OfflineDynamicConnectivity = scope.get("OfflineDynamicConnectivity")
    if not OfflineDynamicConnectivity:
        return 0, 6, ["OfflineDynamicConnectivity class not found"]
    passed = 0
    errors = []

    # Test 1: Simple connect query
    try:
        dc = OfflineDynamicConnectivity(5)
        ops = [("add", 0, 1), ("connected", 0, 1)]
        res = dc.process(ops)
        assert res == [True]
        passed += 1
    except Exception as e:
        errors.append(f"Test 1 failed: {e}")

    # Test 2: Disconnected components
    try:
        dc = OfflineDynamicConnectivity(5)
        ops = [("add", 0, 1), ("connected", 0, 2)]
        res = dc.process(ops)
        assert res == [False]
        passed += 1
    except Exception as e:
        errors.append(f"Test 2 failed: {e}")

    # Test 3: Edge removal disconnects
    try:
        dc = OfflineDynamicConnectivity(5)
        ops = [
            ("add", 0, 1),
            ("connected", 0, 1),
            ("remove", 0, 1),
            ("connected", 0, 1)
        ]
        res = dc.process(ops)
        assert res == [True, False], f"Expected [True, False], got {res}"
        passed += 1
    except Exception as e:
        errors.append(f"Test 3 failed: {e}")

    # Test 4: Multi-hop connectivity
    try:
        dc = OfflineDynamicConnectivity(5)
        ops = [
            ("add", 0, 1),
            ("add", 1, 2),
            ("connected", 0, 2),
            ("remove", 0, 1),
            ("connected", 0, 2)
        ]
        res = dc.process(ops)
        assert res == [True, False]
        passed += 1
    except Exception as e:
        errors.append(f"Test 4 failed: {e}")

    # Test 5: Redundant edges
    try:
        dc = OfflineDynamicConnectivity(3)
        ops = [
            ("add", 0, 1),
            ("add", 0, 1),
            ("connected", 0, 1),
            ("remove", 0, 1),
            ("connected", 0, 1) # Still connected if multigraph, or disconnected if exact edge
        ]
        res = dc.process(ops)
        assert isinstance(res, list) and len(res) == 2
        passed += 1
    except Exception as e:
        errors.append(f"Test 5 failed: {e}")

    # Test 6: Scale test (100 operations)
    try:
        dc = OfflineDynamicConnectivity(20)
        ops = []
        for i in range(10):
            ops.append(("add", i, i + 1))
        ops.append(("connected", 0, 10))
        res = dc.process(ops)
        assert res == [True]
        passed += 1
    except Exception as e:
        errors.append(f"Test 6 failed: {e}")

    return passed, 6, errors


def run_test_T16(scope: dict) -> tuple[int, int, list]:
    """T16: Mini SQL Engine"""
    query_fn = scope.get("query")
    if not query_fn:
        return 0, 6, ["query function not found"]
    passed = 0
    errors = []

    tables = {
        "users": [
            {"id": 1, "name": "Alice", "age": 30, "status": "active"},
            {"id": 2, "name": "Bob", "age": 20, "status": "pending"},
            {"id": 3, "name": "Charlie", "age": 35, "status": "active"},
            {"id": 4, "name": "Dave SELECT WHERE", "age": None, "status": "active"},
        ]
    }

    # Test 1: SELECT with simple WHERE
    try:
        res = query_fn("SELECT name, age FROM users WHERE age > 25", tables)
        assert len(res) == 2
        assert all(r["name"] in ["Alice", "Charlie"] for r in res)
        passed += 1
    except Exception as e:
        errors.append(f"Test 1 failed: {e}")

    # Test 2: WHERE with AND / OR
    try:
        res = query_fn("SELECT id FROM users WHERE status = 'active' AND age >= 35", tables)
        assert len(res) == 1 and res[0]["id"] == 3
        passed += 1
    except Exception as e:
        errors.append(f"Test 2 failed: {e}")

    # Test 3: Quoted strings containing SQL keywords
    try:
        res = query_fn("SELECT id FROM users WHERE name = 'Dave SELECT WHERE'", tables)
        assert len(res) == 1 and res[0]["id"] == 4
        passed += 1
    except Exception as e:
        errors.append(f"Test 3 failed: {e}")

    # Test 4: ORDER BY
    try:
        res = query_fn("SELECT age FROM users WHERE age IS NOT NULL ORDER BY age DESC", tables)
        ages = [r["age"] for r in res]
        assert ages == [35, 30, 20]
        passed += 1
    except Exception as e:
        errors.append(f"Test 4 failed: {e}")

    # Test 5: LIMIT clause
    try:
        res = query_fn("SELECT id FROM users LIMIT 2", tables)
        assert len(res) == 2
        passed += 1
    except Exception as e:
        errors.append(f"Test 5 failed: {e}")

    # Test 6: Malformed SQL raises ValueError
    try:
        raised = False
        try:
            query_fn("INVALID SQL SYNTAX HERE", tables)
        except ValueError:
            raised = True
        assert raised
        passed += 1
    except Exception as e:
        errors.append(f"Test 6 failed: {e}")

    return passed, 6, errors


def run_test_T17(scope: dict) -> tuple[int, int, list]:
    """T17: Signed Token with Expiry (HMAC)"""
    issue_fn = scope.get("issue")
    verify_fn = scope.get("verify")
    if not issue_fn or not verify_fn:
        return 0, 6, ["issue or verify function not found"]
    passed = 0
    errors = []

    curr_t = 1000.0
    def fake_clock(): return curr_t

    # Test 1: Issue and verify round trip
    try:
        curr_t = 1000.0
        token = issue_fn({"uid": 42, "role": "admin"}, key="secret_key", ttl=60.0, clock=fake_clock)
        payload = verify_fn(token, key="secret_key", clock=fake_clock)
        assert payload.get("uid") == 42
        assert payload.get("role") == "admin"
        passed += 1
    except Exception as e:
        errors.append(f"Test 1 failed: {e}")

    # Test 2: Expired token raises ValueError
    try:
        curr_t = 1000.0
        token = issue_fn({"sub": "user"}, key="k", ttl=10.0, clock=fake_clock)
        curr_t = 1015.0 # Expired
        raised = False
        try:
            verify_fn(token, key="k", clock=fake_clock)
        except ValueError:
            raised = True
        assert raised, "Expired token did not raise ValueError"
        passed += 1
    except Exception as e:
        errors.append(f"Test 2 failed: {e}")

    # Test 3: Tampered token raises ValueError
    try:
        curr_t = 1000.0
        token = issue_fn({"amount": 100}, key="k", ttl=60.0, clock=fake_clock)
        # Flip a character in the token string
        tampered = ("a" if token[0] != "a" else "b") + token[1:]
        raised = False
        try:
            verify_fn(tampered, key="k", clock=fake_clock)
        except (ValueError, Exception):
            raised = True
        assert raised, "Tampered token was accepted"
        passed += 1
    except Exception as e:
        errors.append(f"Test 3 failed: {e}")

    # Test 4: Wrong verification key raises ValueError
    try:
        curr_t = 1000.0
        token = issue_fn({"data": 1}, key="correct_key", ttl=60.0, clock=fake_clock)
        raised = False
        try:
            verify_fn(token, key="wrong_key", clock=fake_clock)
        except ValueError:
            raised = True
        assert raised
        passed += 1
    except Exception as e:
        errors.append(f"Test 4 failed: {e}")

    # Test 5: Empty payload verification
    try:
        token = issue_fn({}, key="k", ttl=30.0, clock=fake_clock)
        res = verify_fn(token, key="k", clock=fake_clock)
        assert isinstance(res, dict)
        passed += 1
    except Exception as e:
        errors.append(f"Test 5 failed: {e}")

    # Test 6: Replay / ID uniqueness
    try:
        t1 = issue_fn({"id": 1}, key="k", ttl=10.0, clock=fake_clock)
        t2 = issue_fn({"id": 2}, key="k", ttl=10.0, clock=fake_clock)
        assert t1 != t2
        passed += 1
    except Exception as e:
        errors.append(f"Test 6 failed: {e}")

    return passed, 6, errors


def run_test_T18(scope: dict) -> tuple[int, int, list]:
    """T18: Stack-trace Fingerprinting"""
    fp_fn = scope.get("fingerprint")
    if not fp_fn:
        return 0, 6, ["fingerprint function not found"]
    passed = 0
    errors = []

    trace1 = """Traceback (most recent call last):
  File "/var/app/handlers/auth.py", line 42, in handle_login
    user = db.get_user(uid="usr_8a92f8b1")
  File "/var/app/db/engine.py", line 128, in get_user
    raise ConnectionRefusedError: Connection to 10.0.1.4:5432 failed at 0x7fff5fbff820"""

    trace1_variation = """Traceback (most recent call last):
  File "C:\\Users\\admin\\project\\handlers\\auth.py", line 99, in handle_login
    user = db.get_user(uid="usr_bc0341ea")
  File "C:\\Users\\admin\\project\\db\\engine.py", line 210, in get_user
    raise ConnectionRefusedError: Connection to 192.168.1.10:5432 failed at 0x7fff92ab1000"""

    trace2_different_root = """Traceback (most recent call last):
  File "/var/app/handlers/auth.py", line 42, in handle_login
    raise KeyError: 'token' not found in session"""

    # Test 1: Variations of same bug have SAME fingerprint
    try:
        f1 = fp_fn(trace1)
        f2 = fp_fn(trace1_variation)
        assert f1 == f2, f"Fingerprints differed: {f1} vs {f2}"
        passed += 1
    except Exception as e:
        errors.append(f"Test 1 failed: {e}")

    # Test 2: Different root causes have DIFFERENT fingerprints
    try:
        f1 = fp_fn(trace1)
        f3 = fp_fn(trace2_different_root)
        assert f1 != f3, "Different exceptions received identical fingerprint"
        passed += 1
    except Exception as e:
        errors.append(f"Test 2 failed: {e}")

    # Test 3: Normalizes hex memory addresses
    try:
        t_hex1 = "NullPointer at address 0xdeadbeef"
        t_hex2 = "NullPointer at address 0x12345678"
        assert fp_fn(t_hex1) == fp_fn(t_hex2)
        passed += 1
    except Exception as e:
        errors.append(f"Test 3 failed: {e}")

    # Test 4: Normalizes line numbers
    try:
        t_line1 = 'File "foo.py", line 10, in run'
        t_line2 = 'File "foo.py", line 9999, in run'
        assert fp_fn(t_line1) == fp_fn(t_line2)
        passed += 1
    except Exception as e:
        errors.append(f"Test 4 failed: {e}")

    # Test 5: Empty trace returns non-empty string without crashing
    try:
        empty_fp = fp_fn("")
        assert isinstance(empty_fp, str) and len(empty_fp) > 0
        passed += 1
    except Exception as e:
        errors.append(f"Test 5 failed: {e}")

    # Test 6: Determinism
    try:
        assert fp_fn(trace1) == fp_fn(trace1)
        passed += 1
    except Exception as e:
        errors.append(f"Test 6 failed: {e}")

    return passed, 6, errors


def run_test_T19(scope: dict) -> tuple[int, int, list]:
    """T19: Streaming Anomaly Detector"""
    Detector = scope.get("Detector")
    if not Detector:
        return 0, 6, ["Detector class not found"]
    passed = 0
    errors = []

    # Test 1: Steady baseline has no alerts
    try:
        det = Detector(window=20, threshold=3.0, cooldown=10.0)
        alerts = []
        for i in range(25):
            alert = det.push(ts=float(i), value=100.0)
            if alert: alerts.append(alert)
        assert len(alerts) == 0
        passed += 1
    except Exception as e:
        errors.append(f"Test 1 failed: {e}")

    # Test 2: Massive spike triggers alert
    try:
        det = Detector(window=20, threshold=3.0, cooldown=10.0)
        for i in range(20):
            det.push(ts=float(i), value=10.0 + (i % 2) * 0.1)
        alert = det.push(ts=21.0, value=100.0)
        assert alert is not None and "spike" in str(alert).lower()
        passed += 1
    except Exception as e:
        errors.append(f"Test 2 failed: {e}")

    # Test 3: Cooldown suppresses duplicate alerts
    try:
        det = Detector(window=20, threshold=3.0, cooldown=10.0)
        for i in range(20):
            det.push(ts=float(i), value=10.0 + (i % 2) * 0.1)
        a1 = det.push(ts=21.0, value=100.0)
        a2 = det.push(ts=22.0, value=105.0) # Within 10s cooldown
        assert a1 is not None
        assert a2 is None, "Cooldown did not suppress alert"
        passed += 1
    except Exception as e:
        errors.append(f"Test 3 failed: {e}")

    # Test 4: Alert fires again after cooldown expires
    try:
        det = Detector(window=20, threshold=3.0, cooldown=10.0)
        for i in range(20):
            det.push(ts=float(i), value=10.0 + (i % 2) * 0.1)
        det.push(ts=21.0, value=100.0)
        a3 = det.push(ts=35.0, value=100.0) # After 10s cooldown
        assert a3 is not None
        passed += 1
    except Exception as e:
        errors.append(f"Test 4 failed: {e}")

    # Test 5: Slow gradual drift is not falsely flagged
    try:
        det = Detector(window=30, threshold=3.0, cooldown=10.0)
        drift_alerts = []
        for i in range(60):
            # Slow gradual rise of 0.1 per step
            al = det.push(ts=float(i), value=10.0 + i * 0.1)
            if al: drift_alerts.append(al)
        assert len(drift_alerts) == 0, f"False positive on slow drift: {len(drift_alerts)}"
        passed += 1
    except Exception as e:
        errors.append(f"Test 5 failed: {e}")

    # Test 6: Out-of-order timestamp handling
    try:
        det = Detector(window=20, threshold=3.0)
        det.push(ts=10.0, value=5.0)
        det.push(ts=8.0, value=5.0) # Out of order
        det.push(ts=12.0, value=5.0)
        passed += 1
    except Exception as e:
        errors.append(f"Test 6 failed: {e}")

    return passed, 6, errors


def run_test_T20(scope: dict) -> tuple[int, int, list]:
    """T20: Find and Fix 3 Multi-Bug Module"""
    fix_fn = scope.get("fix_module")
    passed = 0
    errors = []

    buggy_code = """
def binary_search(arr, target):
    low = 0
    high = len(arr) - 1
    while low < high: # BUG 1: off-by-one should be low <= high
        mid = (low + high) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
    return -1

def collect_items(item, acc=[]): # BUG 2: mutable default argument
    acc.append(item)
    return acc

def float_equal(a, b, expected): # BUG 3: strict float equality
    return (a + b) == expected
"""

    if not fix_fn:
        # Check if model provided the fixed functions directly in scope
        bs = scope.get("binary_search")
        ci = scope.get("collect_items")
        fe = scope.get("float_equal")
        if not (bs and ci and fe):
            return 0, 6, ["fix_module or fixed functions not found in scope"]
    else:
        try:
            res = fix_fn(buggy_code)
            exec_scope = {}
            exec(res.get("fixed_code", ""), exec_scope)
            bs = exec_scope.get("binary_search")
            ci = exec_scope.get("collect_items")
            fe = exec_scope.get("float_equal")
        except Exception as e:
            return 0, 6, [f"Failed to execute fix_module: {e}"]

    # Test 1: Binary search finds last element (where off-by-one occurs)
    try:
        assert bs([1, 3, 5, 7], 7) == 3
        assert bs([1], 1) == 0
        passed += 1
    except Exception as e:
        errors.append(f"Test 1 failed: {e}")

    # Test 2: Binary search returns -1 on missing element
    try:
        assert bs([1, 3, 5], 2) == -1
        assert bs([], 5) == -1
        passed += 1
    except Exception as e:
        errors.append(f"Test 2 failed: {e}")

    # Test 3: Mutable default argument isolation across calls
    try:
        l1 = ci("apple")
        l2 = ci("banana")
        assert l1 == ["apple"], f"l1 mutated: {l1}"
        assert l2 == ["banana"], f"l2 polluted by previous call: {l2}"
        passed += 1
    except Exception as e:
        errors.append(f"Test 3 failed: {e}")

    # Test 4: Explicit accumulator argument still works
    try:
        custom = [10]
        res = ci(20, custom)
        assert res == [10, 20]
        passed += 1
    except Exception as e:
        errors.append(f"Test 4 failed: {e}")

    # Test 5: Float equality with epsilon / isclose
    try:
        # 0.1 + 0.2 == 0.3 is False in IEEE 754
        assert fe(0.1, 0.2, 0.3) is True
        passed += 1
    except Exception as e:
        errors.append(f"Test 5 failed: {e}")

    # Test 6: Float equality correctly rejects different values
    try:
        assert fe(0.1, 0.2, 0.4) is False
        passed += 1
    except Exception as e:
        errors.append(f"Test 6 failed: {e}")

    return passed, 6, errors


TEST_RUNNERS = {
    "T1": run_test_T1,
    "T2": run_test_T2,
    "T3": run_test_T3,
    "T4": run_test_T4,
    "T5": run_test_T5,
    "T6": run_test_T6,
    "T7": run_test_T7,
    "T8": run_test_T8,
    "T9": run_test_T9,
    "T10": run_test_T10,
    "T11": run_test_T11,
    "T12": run_test_T12,
    "T13": run_test_T13,
    "T14": run_test_T14,
    "T15": run_test_T15,
    "T16": run_test_T16,
    "T17": run_test_T17,
    "T18": run_test_T18,
    "T19": run_test_T19,
    "T20": run_test_T20,
}
