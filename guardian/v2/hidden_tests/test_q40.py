def run_test(mod):
    Cls = getattr(mod, "DataAuditor", None)
    if Cls is None:
        return False, "DataAuditor class missing"
    try:
        obj = Cls()
        samples = [
            {"id": "1", "prompt": "print(1)", "license": "MIT"},
            {"id": "2", "prompt": "print(1)", "license": "MIT"},
            {"id": "3", "prompt": "def bad(:", "license": "Apache"},
            {"id": "4", "prompt": "valid", "license": None},
        ]
        res = obj.audit_dataset(samples, test_samples=[{"id": "t1", "prompt": "valid"}])
        if not isinstance(res, dict):
            return False, "Return must be dict"
        if not all(k in res for k in ["duplicates", "syntax_errors", "flagged_count"]):
            return False, "Schema keys missing"
        if res.get("flagged_count", 0) < 1:
            return False, "Expected flagged issues"
        return True, "Passed all assertions"
    except Exception as e:
        return False, f"Exception: {e}"
