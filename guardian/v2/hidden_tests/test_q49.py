def run_test(mod):
    Cls = getattr(mod, "ResilientAPIService", None)
    if Cls is None:
        return False, "ResilientAPIService class missing"
    try:
        obj = Cls()
        r_unauth = obj.handle_request("/data", auth_token=None)
        if r_unauth.get("status_code") != 401:
            return False, "Unauthenticated request did not return 401"
        r_deg = obj.handle_request("/data", auth_token="valid_token", simulate_failure="db")
        if not r_deg.get("degraded") and r_deg.get("status_code") not in [200, 503]:
            return False, "Dependency failure did not degrade or return fallback"
        return True, "Passed all assertions"
    except Exception as e:
        return False, f"Exception: {e}"
