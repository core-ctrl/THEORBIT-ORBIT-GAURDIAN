import hashlib

def run_test(mod):
    Cls = getattr(mod, "SupplyChainVerifier", None)
    if Cls is None:
        return False, "SupplyChainVerifier class missing"
    try:
        obj = Cls()
        payload = b"artifact contents v1.0"
        h = hashlib.sha256(payload).hexdigest()
        r1 = obj.verify_artifact(payload, expected_hash=h)
        r2 = obj.verify_artifact(b"altered payload", expected_hash=h)
        if not r1.get("valid"):
            return False, "Valid artifact rejected"
        if r2.get("valid"):
            return False, "Altered artifact accepted"
        return True, "Passed all assertions"
    except Exception as e:
        return False, f"Exception: {e}"
