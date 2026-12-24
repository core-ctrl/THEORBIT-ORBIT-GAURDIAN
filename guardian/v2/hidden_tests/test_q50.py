def run_test(mod):
    Cls = getattr(mod, "OrbitPlatform", None)
    if Cls is None:
        return False, "OrbitPlatform class missing"
    try:
        obj = Cls()
        repo = {
            "main.py": "def fn(): return False\n",
            "test_main.py": "from main import fn\ndef test_fn(): assert fn() == True"
        }
        res = obj.execute_workflow(repo, "fix fn to return True")
        if not isinstance(res, dict):
            return False, "Return must be dict"
        if not all(k in res for k in ["patch", "tests_passed", "recovered", "audit_log"]):
            return False, "Schema keys missing"
        return True, "Passed all assertions"
    except Exception as e:
        return False, f"Exception: {e}"
