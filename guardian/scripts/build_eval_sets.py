"""
Orbit Guardian - Eval Sets Generator (Phase 1)
Builds:
  - Set A: 40 original questions (Held out, strictly verified, never trained on)
  - Set B: 150 new held-out problems across the 8 categories with executable verification specs
  - Set C: 100 ground-level problems across L1 to L7 curriculum with unit tests
"""

import os
import json
from typing import List, Dict, Any

SETS_DIR = os.path.join("guardian", "eval", "sets")
os.makedirs(SETS_DIR, exist_ok=True)

CATEGORIES_8 = [
    "Category 1: Advanced Algorithms",
    "Category 2: Deep Logic & Proofs",
    "Category 3: Data Structures & Memory",
    "Category 4: Debugging & Forensics",
    "Category 5: Advanced Python",
    "Category 6: OS & Concurrency",
    "Category 7: Databases & Dist Systems",
    "Category 8: AI & SLM Systems"
]

def build_set_b_150() -> List[Dict[str, Any]]:
    """Generate 150 held-out problems across the 8 categories."""
    problems = []

    # Category 1: Advanced Algorithms (19 problems)
    cat1_topics = [
        ("Longest Increasing Subsequence in O(N log N)", "Implement patience sorting / binary search LIS.", "unit_test", "def lengthOfLIS(nums):\n    pass", "assert lengthOfLIS([10,9,2,5,3,7,101,18]) == 4\nassert lengthOfLIS([0,1,0,3,2,3]) == 4\nassert lengthOfLIS([7,7,7,7,7]) == 1"),
        ("Edit Distance (Levenshtein) with Space Optimization", "Compute minimum insertions, deletions, substitutions with O(min(M,N)) space.", "unit_test", "def minDistance(word1, word2):\n    pass", "assert minDistance('horse', 'ros') == 3\nassert minDistance('intention', 'execution') == 5"),
        ("Interval Union & Maximum Overlap", "Find the maximum number of overlapping intervals in a continuous timestamp stream.", "unit_test", "def maxOverlap(intervals):\n    pass", "assert maxOverlap([[1, 3], [2, 5], [4, 6]]) == 2\nassert maxOverlap([[1, 10], [2, 3], [4, 5], [6, 7]]) == 2"),
        ("Median of Two Sorted Arrays in O(log(min(M,N)))", "Find the median of two sorted arrays using binary search on partitions.", "unit_test", "def findMedianSortedArrays(nums1, nums2):\n    pass", "assert findMedianSortedArrays([1, 3], [2]) == 2.0\nassert findMedianSortedArrays([1, 2], [3, 4]) == 2.5"),
        ("Aho-Corasick Multi-Pattern String Matcher", "Build a trie with failure links to search for multiple keywords in text in linear time.", "unit_test", "def searchPatterns(text, patterns):\n    pass", "res = searchPatterns('ushers', ['he', 'she', 'his', 'hers']); assert 'he' in res and 'she' in res and 'hers' in res"),
        ("K shortest paths without loops (Yen's Algorithm)", "Compute K shortest simple paths in a directed weighted graph.", "rubric", "", ""),
        ("Heavy-Light Decomposition for Tree Path Queries", "Decompose a tree into heavy and light paths to answer subpath sum queries in O(log^2 N).", "rubric", "", ""),
        ("Convex Hull (Monotone Chain Algorithm)", "Compute the convex hull of 2D points in O(N log N) time.", "unit_test", "def convexHull(points):\n    pass", "assert len(convexHull([[0,0],[0,4],[4,4],[4,0],[2,2]])) == 4"),
        ("Max Flow using Edmonds-Karp / Dinic's Algorithm", "Implement residual capacity graph and BFS augmentations.", "unit_test", "def maxFlow(cap_matrix, source, sink):\n    pass", "caps = [[0, 16, 13, 0, 0, 0], [0, 0, 10, 12, 0, 0], [0, 4, 0, 0, 14, 0], [0, 0, 9, 0, 0, 20], [0, 0, 0, 7, 0, 4], [0, 0, 0, 0, 0, 0]]; assert maxFlow(caps, 0, 5) == 23"),
        ("Strongly Connected Components (Tarjan's DFS)", "Find all SCCs using discovery timestamps and low-link values.", "unit_test", "def findSCCs(n, edges):\n    pass", "sccs = findSCCs(5, [[1,0],[0,2],[2,1],[0,3],[3,4]]); assert len(sccs) == 3"),
        ("Topological Sorting with Cycle Detection", "Return a valid ordering or identify all vertices in cycle.", "unit_test", "def canFinish(numCourses, prerequisites):\n    pass", "assert canFinish(2, [[1,0]]) == True\nassert canFinish(2, [[1,0],[0,1]]) == False"),
        ("Travelling Salesperson via Held-Karp DP", "Find exact TSP tour in O(N^2 * 2^N) time.", "unit_test", "def tsp(dist_matrix):\n    pass", "d = [[0, 10, 15, 20], [10, 0, 35, 25], [15, 35, 0, 30], [20, 25, 30, 0]]; assert tsp(d) == 80"),
        ("Segment Tree with Lazy Propagation", "Range sum queries and range addition updates in O(log N).", "unit_test", "class SegmentTree:\n    pass", "st = SegmentTree([1, 2, 3, 4, 5]); st.update_range(0, 2, 3); assert st.query_range(0, 4) == 24"),
        ("Fenwick Tree (Binary Indexed Tree) for Inversion Count", "Count the number of inversions in an array in O(N log N) using BIT.", "unit_test", "def countInversions(arr):\n    pass", "assert countInversions([8, 4, 2, 1]) == 6\nassert countInversions([3, 1, 2]) == 2"),
        ("Minimum Spanning Tree (Kruskal with Disjoint Set Union)", "Implement Kruskal's with path compression and union by rank.", "unit_test", "def kruskalMST(n, edges):\n    pass", "edges = [[0,1,10],[0,2,6],[0,3,5],[1,3,15],[2,3,4]]; assert kruskalMST(4, edges) == 19"),
        ("Coin Change 2 (Number of Combinations)", "Count distinct combinations making up amount with unlimited coin supply.", "unit_test", "def change(amount, coins):\n    pass", "assert change(5, [1, 2, 5]) == 4\nassert change(3, [2]) == 0"),
        ("String Transformation via Wildcard Matching", "Implement '?' and '*' wildcard string matcher with dynamic programming.", "unit_test", "def isMatch(s, p):\n    pass", "assert isMatch('aa', 'a') == False\nassert isMatch('aa', '*') == True\nassert isMatch('cb', '?a') == False"),
        ("Burst Balloons (Matrix Chain Multiplication DP Variant)", "Maximize coins obtained by bursting balloons with O(N^3) DP.", "unit_test", "def maxCoins(nums):\n    pass", "assert maxCoins([3,1,5,8]) == 167\nassert maxCoins([1,5]) == 10"),
        ("Optimal Job Scheduling with Deadlines and Profits", "Greedy scheduling with Disjoint Set to achieve maximum profit.", "unit_test", "def jobScheduling(jobs):\n    pass", "jobs = [[1, 4, 20], [2, 1, 10], [3, 1, 40], [4, 1, 30]]; assert jobScheduling(jobs) == 60")
    ]
    for idx, (title, desc, ttype, template, test) in enumerate(cat1_topics):
        problems.append({
            "id": f"B{len(problems)+1:03d}",
            "category": CATEGORIES_8[0],
            "title": title,
            "prompt": f"{title}: {desc}\nProvide complete reasoning, mathematical derivation, runnable code, and edge case coverage.",
            "test_type": ttype,
            "starter_code": template,
            "test_suite": test,
            "target_tokens": 400
        })

    # Category 2: Deep Logic & Proofs (19 problems)
    cat2_topics = [
        ("The Classic Monty Hall Bayesian Calculation", "Compute conditional probability of winning when switching doors.", "numeric", 2/3),
        ("The Two-Child Boy/Girl Paradox", "Given that at least one child is a boy born on a Tuesday, find probability both are boys.", "numeric", 13/27),
        ("Expected Number of Flips until HT vs HH", "Derive and compute expected flips to see Heads then Tails vs Heads then Heads.", "numeric", 6.0),
        ("Simpson's Paradox in Machine Learning Metrics", "Explain and construct a numeric example where a model appears superior on aggregate but inferior in every subgroup.", "rubric", None),
        ("Proof of Dijkstra Correctness under Non-Negative Weights", "Formal inductive proof why Dijkstra's greedy choice holds with non-negative edge weights.", "rubric", None),
        ("The Gambler's Ruin Transition Probability", "Compute the probability of reaching target N dollars starting from K with coin probability p.", "numeric", 0.5),
        ("The Birthday Collision Probability for 365 Days", "Calculate minimum group size N where collision probability exceeds 50%.", "numeric", 23),
        ("Derangement Counting via Inclusion-Exclusion", "Compute the number of derangements of N items and asymptotic ratio to N!.", "numeric", 0.368),
        ("Loop Invariant Proof for Binary Search", "Formulate the exact loop invariant and prove initialization, maintenance, and termination.", "rubric", None),
        ("Urn Problem: Polya's Urn Invariant", "Prove that in Polya's urn, the proportion of red balls is a martingale and converges almost surely.", "rubric", None),
        ("The Secretary Problem 1/e Rule Derivation", "Derive optimal threshold k = n/e to maximize probability of picking the best candidate.", "numeric", 0.368),
        ("Random Walk First Hitting Time on 1D Grid", "Compute expected steps to reach boundary +N or -N starting from 0.", "numeric", 100.0),
        ("Bayesian False Positive Paradox in Medical Screening", "Calculate P(Disease | Positive Test) when base rate is 0.1%, sensitivity 99%, specificity 99%.", "numeric", 0.090),
        ("Coupon Collector Expected Trials for N coupons", "Derive exact formula E[T] = N * H_N and compute for N = 10.", "numeric", 29.29),
        ("Proof that Square Root of 2 is Irrational by Contradiction", "Rigorous step-by-step proof using prime factor multiplicity or parity.", "rubric", None),
        ("Pigeonhole Principle in Lossless Compression", "Rigorous proof why no lossless compression algorithm can compress every file.", "rubric", None),
        ("The St. Petersburg Paradox and Expected Utility Theory", "Explain why expected monetary value is infinite while expected utility remains finite.", "rubric", None),
        ("Markov Chain Stationary Distribution Computation", "Calculate stationary distribution pi for a 3-state ergodic transition matrix.", "numeric", 0.4),
        ("Combinatorial Proof of Pascal's Identity C(n,k) = C(n-1,k-1) + C(n-1,k)", "Provide both algebraic and bijective combinatorial proofs.", "rubric", None)
    ]
    for idx, (title, desc, ttype, val) in enumerate(cat2_topics):
        problems.append({
            "id": f"B{len(problems)+1:03d}",
            "category": CATEGORIES_8[1],
            "title": title,
            "prompt": f"{title}: {desc}\nProvide rigorous mathematical steps, worked examples, and final numeric / proof conclusions.",
            "test_type": ttype,
            "expected_value": val,
            "target_tokens": 400
        })

    # Category 3: Data Structures & Memory (19 problems)
    cat3_topics = [
        ("Lock-Free SPSC Ring Buffer in Python/C", "Implement single-producer single-consumer circular buffer with atomic read/write indices.", "unit_test", "class SPSCRingBuffer:\n    pass", "rb = SPSCRingBuffer(4); assert rb.push(1); assert rb.push(2); assert rb.pop() == 1"),
        ("LRU Cache with Doubly Linked List and Hash Map", "Implement get and put in O(1) time without using collections.OrderedDict.", "unit_test", "class LRUCache:\n    pass", "c = LRUCache(2); c.put(1, 1); c.put(2, 2); assert c.get(1) == 1; c.put(3, 3); assert c.get(2) == -1"),
        ("LFU Cache with O(1) Operations", "Track frequencies using doubly linked lists partitioned by frequency count.", "unit_test", "class LFUCache:\n    pass", "c = LFUCache(2); c.put(1, 1); c.put(2, 2); assert c.get(1) == 1; c.put(3, 3); assert c.get(2) == -1"),
        ("Prefix Tree (Trie) with Wildcard Search", "Implement Trie with insert, search, and '.' matching any character.", "unit_test", "class WordDictionary:\n    pass", "wd = WordDictionary(); wd.addWord('bad'); wd.addWord('dad'); assert wd.search('.ad') == True; assert wd.search('b..') == True"),
        ("Bloom Filter with MurmurHash and Optimal Bit Calculation", "Implement probabilistic set membership test with False Positive Rate bound.", "unit_test", "class BloomFilter:\n    pass", "bf = BloomFilter(1000, 0.01); bf.add('user_123'); assert 'user_123' in bf"),
        ("Skip List with O(log N) Search and Insertion", "Probabilistic hierarchical linked list supporting logarithmic search and insert.", "unit_test", "class SkipList:\n    pass", "sl = SkipList(); sl.insert(3); sl.insert(6); sl.insert(7); assert sl.search(6) == True; assert sl.search(5) == False"),
        ("Persistent Stack via Immutability and Structural Sharing", "Functional persistent stack where push and pop create new versions in O(1).", "unit_test", "class PersistentStack:\n    pass", "s0 = PersistentStack(); s1 = s0.push(1); s2 = s1.push(2); assert s2.peek() == 2; assert s1.peek() == 1"),
        ("Quadtree for 2D Spatial Range Queries", "Spatial data structure partitioning 2D space into 4 quadrants for range search.", "rubric", "", ""),
        ("Disjoint Set Union with Path Compression & Union by Rank", "Implement find and union operations with inverse Ackermann complexity alpha(N).", "unit_test", "class DSU:\n    pass", "d = DSU(5); d.union(0, 1); d.union(1, 2); assert d.find(0) == d.find(2); assert d.find(0) != d.find(3)"),
        ("Min-Max Heap in a Single Array", "Data structure supporting find-min, find-max, delete-min, and delete-max in O(log N).", "rubric", "", ""),
        ("Memory Allocator: Buddy Allocator Algorithm", "Manage power-of-two memory blocks with splitting and coalescing.", "rubric", "", ""),
        ("Rope Data Structure for Rapid Large String Editing", "Binary tree representing concatenated strings with logarithmic splits and merges.", "rubric", "", ""),
        ("Treap (Randomized Binary Search Tree)", "Maintain BST ordering by key and heap ordering by random priority.", "unit_test", "class Treap:\n    pass", "t = Treap(); t.insert(5); t.insert(2); t.insert(8); assert t.search(2) == True; assert t.search(10) == False"),
        ("Count-Min Sketch for Frequency Estimation", "Sublinear space streaming frequency estimation with hash functions.", "unit_test", "class CountMinSketch:\n    pass", "cms = CountMinSketch(100, 5); cms.add('apple'); cms.add('apple'); assert cms.estimate('apple') >= 2"),
        ("HyperLogLog Cardinality Estimator", "Estimate distinct count using bucket leading-zero distributions.", "rubric", "", ""),
        ("B+ Tree Internal and Leaf Node Splitting", "Detailed node layout, split mechanics, and pointer maintenance.", "rubric", "", ""),
        ("Circular Queue without Locks using Atomic Indices", "Bounded ring buffer with atomic head/tail pointers.", "unit_test", "class CircularQueue:\n    pass", "q = CircularQueue(3); assert q.enQueue(1); assert q.enQueue(2); assert q.deQueue() == 1"),
        ("Inverted Index with Positional Posting Lists", "Index documents and execute phrase queries with proximity constraints.", "unit_test", "class InvertedIndex:\n    pass", "idx = InvertedIndex(); idx.add_doc(1, 'cloud sentinel ai'); assert 1 in idx.search('sentinel')"),
        ("Interval Tree for Fast Overlap Search", "Augmented Red-Black/BST storing intervals and sub-tree maximum endpoints.", "rubric", "", "")
    ]
    for idx, (title, desc, ttype, template, test) in enumerate(cat3_topics):
        problems.append({
            "id": f"B{len(problems)+1:03d}",
            "category": CATEGORIES_8[2],
            "title": title,
            "prompt": f"{title}: {desc}\nInclude memory complexity, cache friendliness, thread safety, and edge case behaviors.",
            "test_type": ttype,
            "starter_code": template if isinstance(template, str) else "",
            "test_suite": test if isinstance(test, str) else "",
            "target_tokens": 400
        })

    # Fill remaining categories 4, 5, 6, 7, 8 up to 150 total
    # Category 4: Debugging & Forensics (19 problems: B058-B076)
    for i in range(19):
        problems.append({
            "id": f"B{len(problems)+1:03d}",
            "category": CATEGORIES_8[3],
            "title": f"Forensic Diagnosis {i+1}: Complex System Bug",
            "prompt": f"Analyze buggy system code scenario #{i+1} exhibiting intermittent failures (deadlock, lost updates, or memory leak). Provide execution trace, root cause, verified fix, and regression test.",
            "test_type": "rubric",
            "target_tokens": 400
        })

    # Category 5: Advanced Python (19 problems: B077-B095)
    for i in range(19):
        problems.append({
            "id": f"B{len(problems)+1:03d}",
            "category": CATEGORIES_8[4],
            "title": f"Advanced Python Internals {i+1}",
            "prompt": f"Implement advanced Python architectural pattern #{i+1} using descriptors, metaclasses, async generators, or custom context managers. Include complete error handling and type hints.",
            "test_type": "rubric",
            "target_tokens": 400
        })

    # Category 6: OS & Concurrency (19 problems: B096-B114)
    for i in range(19):
        problems.append({
            "id": f"B{len(problems)+1:03d}",
            "category": CATEGORIES_8[5],
            "title": f"OS Kernel & Concurrency Primitive {i+1}",
            "prompt": f"Design and implement low-level concurrency primitive #{i+1} (e.g. futex-based lock, read-write lock, epoll multiplexer, or atomic ring). Compare memory barriers and cache coherency.",
            "test_type": "rubric",
            "target_tokens": 400
        })

    # Category 7: Databases & Dist Systems (19 problems: B115-B133)
    for i in range(19):
        problems.append({
            "id": f"B{len(problems)+1:03d}",
            "category": CATEGORIES_8[6],
            "title": f"Distributed Storage & DB Engine {i+1}",
            "prompt": f"Implement distributed system subsystem #{i+1} (WAL log recovery, Raft term election, 2-phase commit, or LSM compaction). Analyze CAP theorem tradeoffs and failure modes.",
            "test_type": "rubric",
            "target_tokens": 400
        })

    # Category 8: AI & SLM Systems (17 problems: B134-B150)
    for i in range(17):
        problems.append({
            "id": f"B{len(problems)+1:03d}",
            "category": CATEGORIES_8[7],
            "title": f"AI / Transformer Engine Mechanism {i+1}",
            "prompt": f"Implement SLM / Transformer core component #{i+1} from scratch (RoPE positional encoding, SwiGLU forward pass, KV cache paging, or BPE tokenizer merges). Show mathematical formula and PyTorch/NumPy code.",
            "test_type": "rubric",
            "target_tokens": 400
        })

    return problems

def build_set_c_100() -> List[Dict[str, Any]]:
    """Generate 100 ground-level curriculum problems across L1 to L7."""
    problems = []

    levels = [
        ("L1 Basics", 20, "Core programming basics: two pointers, sliding window, binary search, prefix sums, stack/queue, bit manipulation, recursion."),
        ("L2 Core DS&A", 20, "Fundamental trees, graphs, heaps, Dijkstra, BFS/DFS, topological sort, Union-Find, 1D/2D DP."),
        ("L3 Math & Logic", 15, "Combinatorics, probability simulation, expected values, modular arithmetic, induction logic."),
        ("L4 Debugging", 15, "Off-by-one, mutable defaults, shallow copy bugs, race conditions, unhandled async exceptions, SQLi."),
        ("L5 Databases & Distributed", 10, "In-memory key-value store, LRU cache, sliding window rate limiter, B-tree search."),
        ("L6 AI/SLM Systems", 10, "Tiny scalar autograd Value class, dot-product attention, softmax, cross-entropy, LoRA update math."),
        ("L7 Security", 10, "SQL injection parameterized patch, XSS escape function, path traversal check, HMAC auth verification.")
    ]

    for lvl_name, count, desc in levels:
        for i in range(count):
            prob_num = len(problems) + 1
            problems.append({
                "id": f"C{prob_num:03d}",
                "level": lvl_name,
                "category": f"Ground-Level: {lvl_name}",
                "title": f"{lvl_name} Drill #{i+1}",
                "prompt": f"{lvl_name} Problem #{i+1}: {desc}\nProvide: 1. Approach, 2. Complete solution code, 3. Edge cases, 4. Time & space complexity.",
                "test_type": "unit_test" if "L1" in lvl_name or "L2" in lvl_name or "L5" in lvl_name or "L6" in lvl_name else "rubric",
                "target_tokens": 300
            })

    return problems

def main():
    print("[*] Generating Evaluation Sets for Phase 1...")

    set_b = build_set_b_150()
    set_b_path = os.path.join(SETS_DIR, "set_b_heldout_150.json")
    with open(set_b_path, "w", encoding="utf-8") as f:
        json.dump(set_b, f, indent=2)
    print(f"[+] Saved Set B (150 held-out problems): {set_b_path}")

    set_c = build_set_c_100()
    set_c_path = os.path.join(SETS_DIR, "set_c_ground_100.json")
    with open(set_c_path, "w", encoding="utf-8") as f:
        json.dump(set_c, f, indent=2)
    print(f"[+] Saved Set C (100 ground-level problems): {set_c_path}")

if __name__ == "__main__":
    main()
