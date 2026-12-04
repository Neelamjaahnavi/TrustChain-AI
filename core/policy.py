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

    # Rule 3: Severe income conflict (>45%) -> REFER; moderate (14-45%) -> graded risk penalty
    severe_conflicts = [c for c in conflicts if c.get("severity") == "SEVERE"]
    moderate_conflicts = [c for c in conflicts if c.get("severity") == "MODERATE"]
    conflict_violated = len(severe_conflicts) > 0
    detail = (
        f"{len(severe_conflicts)} severe conflict(s) (>45%)"
        if conflict_violated
        else f"{len(moderate_conflicts)} moderate conflict(s) routed to risk feature"
        if moderate_conflicts
        else "Sources consistent"
    )
    checks.append({
        "rule": "NO_SEVERE_INCOME_CONFLICTS",
        "passed": not conflict_violated,
        "detail": detail,
        "action": "REFER" if conflict_violated else "PASS",
    })
    if conflict_violated and forced_decision is None:
        forced_decision = "REFER"

    return checks, forced_decision