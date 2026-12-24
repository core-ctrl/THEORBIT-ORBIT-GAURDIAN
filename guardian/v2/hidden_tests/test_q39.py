def run_test(mod):
    Cls = getattr(mod, "AutonomousDebugger", None)
    if Cls is None:
        return False, "AutonomousDebugger class missing"
    try:
        obj = Cls(budget=5)
        res = obj.repair("def add(a, b): return a - b", "assert add(1, 2) == 3")
        if not isinstance(res, dict):
            return False, "Return must be dict"
        if not all(k in res for k in ["reproduced", "patch", "resolved", "attempts"]):
            return False, "Schema keys missing"
        if res.get("attempts", 0) > 5:
            return False, "Budget exceeded"
        return True, "Passed all assertions"
    except Exception as e:
        return False, f"Exception: {e}"
