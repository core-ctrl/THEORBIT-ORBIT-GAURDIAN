def run_test(mod):
    Cls = getattr(mod, "IncrementalBuildEngine", None)
    if Cls is None:
        return False, "IncrementalBuildEngine class missing"
    try:
        obj = Cls()
        tasks = {
            "compile": {"inputs": ["main.c"], "deps": []},
            "link": {"inputs": ["main.o"], "deps": ["compile"]}
        }
        r1 = obj.build(tasks)
        if "compile" not in r1.get("executed", []):
            return False, "First build must execute tasks"
        r2 = obj.build(tasks, cache=r1.get("artifacts", {}))
        if "compile" in r2.get("executed", []):
            return False, "Cached tasks should not re-execute"
        return True, "Passed all assertions"
    except Exception as e:
        return False, f"Exception: {e}"
