def run_test(mod):
    Cls = getattr(mod, "DependencyResolver", None)
    if Cls is None:
        return False, "DependencyResolver class missing"
    try:
        obj = Cls()
        direct = {"pkgA": ">=1.0.0"}
        catalog = {
            "pkgA": {"1.0.0": {"deps": {"pkgB": "2.0.0"}}},
            "pkgB": {"2.0.0": {"deps": {}}}
        }
        res = obj.resolve(direct, catalog)
        if not res.get("resolved"):
            return False, "Resolution failed"
        if "pkgB" not in res.get("sbom", {}):
            return False, "Transitive dependency pkgB missing from SBOM"
        return True, "Passed all assertions"
    except Exception as e:
        return False, f"Exception: {e}"
