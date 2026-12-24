def run_test(mod):
    Cls = getattr(mod, "TimelineReconstructor", None)
    if Cls is None:
        return False, "TimelineReconstructor class missing"
    try:
        obj = Cls()
        logs = [
            {"id": "e2", "timestamp": 1005, "caused_by": "e1"},
            {"id": "e1", "timestamp": 1010},
        ]
        res = obj.reconstruct(logs)
        if len(res) != 2:
            return False, "Expected 2 events"
        if res[0]["id"] != "e1":
            return False, "Causal parent must precede child despite clock skew"
        return True, "Passed all assertions"
    except Exception as e:
        return False, f"Exception: {e}"
