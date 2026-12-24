def run_test(mod):
    Cls = getattr(mod, "SecretScanner", None)
    if Cls is None:
        return False, "SecretScanner class missing"
    try:
        obj = Cls()
        secret_str = "sk_live_994821a8f9b8c7d6e5f4a3b2c1d0e9f8"
        text = f"API_KEY = '{secret_str}'\n# Safe comment"
        findings = obj.scan_content(text)
        if len(findings) == 0:
            return False, "Failed to detect API secret"
        for item in findings:
            if secret_str in item.get("masked_secret", ""):
                return False, "Discovered secret was printed unmasked"
        return True, "Passed all assertions"
    except Exception as e:
        return False, f"Exception: {e}"
