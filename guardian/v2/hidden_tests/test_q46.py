def run_test(mod):
    Cls = getattr(mod, "Config3WayMerger", None)
    if Cls is None:
        return False, "Config3WayMerger class missing"
    try:
        obj = Cls()
        base = {"timeout": 30, "retries": 3}
        ours = {"timeout": 60, "retries": 3}
        theirs = {"timeout": 30, "retries": 5}
        r_clean = obj.merge(base, ours, theirs)
        if not r_clean.get("success"):
            return False, "Independent edits failed to merge cleanly"
        if r_clean["merged"].get("timeout") != 60 or r_clean["merged"].get("retries") != 5:
            return False, "Merged values mismatch"
        # Conflict test
        c_theirs = {"timeout": 90, "retries": 3}
        r_conflict = obj.merge(base, ours, c_theirs)
        if r_conflict.get("success"):
            return False, "Conflicting edits should not report success"
        return True, "Passed all assertions"
    except Exception as e:
        return False, f"Exception: {e}"
