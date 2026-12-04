def evaluate_policies(dti: float | None, missing_info: list[str], conflicts: list[dict]) -> tuple[list[dict], str | None]:
    checks = []
    forced_decision = None

    # Rule 1: DTI above 50% -> REJECT
    dti_violated = dti is not None and dti > 0.50
    checks.append({
        "rule": "MAX_DTI_50_PCT",
        "passed": not dti_violated,
        "detail": f"DTI={dti:.2%}" if dti is not None else "DTI unavailable",
        "action": "REJECT" if dti_violated else "PASS",
    })
    if dti_violated:
        forced_decision = "REJECT"

    # Rule 2: Missing ID or income proof -> REFER
    missing_violated = len(missing_info) > 0
    checks.append({
        "rule": "MANDATORY_DOCS_PRESENT",
        "passed": not missing_violated,
        "detail": f"Missing: {missing_info}" if missing_violated else "All required documents verified",
        "action": "REFER" if missing_violated else "PASS",
    })
    if missing_violated and forced_decision is None:
        forced_decision = "REFER"

    # Rule 3: Unresolved major conflict (>20% discrepancy) -> REFER
    major_conflicts = [c for c in conflicts if c.get("severity") == "MAJOR"]
    conflict_violated = len(major_conflicts) > 0
    checks.append({
        "rule": "NO_UNRESOLVED_MAJOR_CONFLICTS",
        "passed": not conflict_violated,
        "detail": f"{len(major_conflicts)} major conflict(s) detected" if conflict_violated else "Sources consistent",
        "action": "REFER" if conflict_violated else "PASS",
    })
    if conflict_violated and forced_decision is None:
        forced_decision = "REFER"

    return checks, forced_decision