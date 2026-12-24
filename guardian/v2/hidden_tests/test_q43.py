def run_test(mod):
    Cls = getattr(mod, "K8sPolicyValidator", None)
    if Cls is None:
        return False, "K8sPolicyValidator class missing"
    try:
        obj = Cls()
        bad_manifest = {
            "apiVersion": "v1", "kind": "Pod",
            "spec": {"containers": [{"name": "app", "securityContext": {"privileged": True}}]}
        }
        good_manifest = {
            "apiVersion": "v1", "kind": "Pod",
            "spec": {"containers": [{"name": "app", "securityContext": {"privileged": False, "runAsNonRoot": True}}]}
        }
        r_bad = obj.validate_manifest(bad_manifest)
        r_good = obj.validate_manifest(good_manifest)
        if len(r_bad) == 0:
            return False, "Failed to catch privileged container"
        return True, "Passed all assertions"
    except Exception as e:
        return False, f"Exception: {e}"
