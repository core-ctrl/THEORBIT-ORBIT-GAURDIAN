def run_test(mod):
    Cls = getattr(mod, "TaintAnalyzer", None)
    if Cls is None:
        return False, "TaintAnalyzer class missing"
    try:
        obj = Cls()
        code_vuln = "x = get_user_input()\nexecute_query(x)"
        code_safe = "x = get_user_input()\nx = sanitize(x)\nexecute_query(x)"
        r_vuln = obj.analyze_code(code_vuln, sources=["get_user_input"], sinks=["execute_query"])
        r_safe = obj.analyze_code(code_safe, sources=["get_user_input"], sinks=["execute_query"], sanitizers=["sanitize"])
        if len(r_vuln) == 0:
            return False, "Failed to flag unsanitized source to sink flow"
        if len(r_safe) != 0:
            return False, "Sanitizer did not clear taint"
        return True, "Passed all assertions"
    except Exception as e:
        return False, f"Exception: {e}"
