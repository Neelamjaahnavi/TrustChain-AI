import numpy as np
from core.schemas import Evidence


def _clamp(val: float) -> float:
    return round(float(np.clip(val, -1.0, 1.0)), 4)


def extract_evidence_and_checks(app: dict) -> tuple[list[Evidence], list[dict], list[str], float | None]:
    ts = app.get("timestamp", "2026-11-01T00:00:00")
    sources = app.get("sources", {})
    evidence_list: list[Evidence] = []
    conflicts: list[dict] = []
    missing_info: list[str] = []

    # Check required ID
    if not app.get("id_verified", False):
        missing_info.append("id_verified")

    # 1. Credit Bureau
    cb = sources.get("credit_bureau", {})
    credit_score = cb.get("credit_score")
    if credit_score is not None:
        # 660 neutral; 780 -> +1.0; 540 -> -1.0
        sig = _clamp((credit_score - 660.0) / 120.0)
        evidence_list.append(Evidence(
            id="ev_credit_score",
            source="credit_bureau",
            field="credit_score",
            value=credit_score,
            signal=sig,
            timestamp=ts,
        ))
    else:
        missing_info.append("credit_score")

    # 2. Bank Statement (Income + Debt -> DTI)
    bs = sources.get("bank_statement", {})
    verified_inc = bs.get("verified_income")
    annual_debt = bs.get("annual_debt")
    dti = None

    if verified_inc is not None and verified_inc > 0:
        inc_sig = _clamp((verified_inc - 65000.0) / 45000.0)
        evidence_list.append(Evidence(
            id="ev_verified_income",
            source="bank_statement",
            field="verified_income",
            value=verified_inc,
            signal=inc_sig,
            timestamp=ts,
        ))
        if annual_debt is not None:
            dti = round(annual_debt / verified_inc, 4)
            # DTI 0.36 neutral; <=0.16 -> +1.0; >=0.56 -> -1.0
            dti_sig = _clamp((0.36 - dti) / 0.20)
            evidence_list.append(Evidence(
                id="ev_dti_ratio",
                source="bank_statement",
                field="dti_ratio",
                value=dti,
                signal=dti_sig,
                timestamp=ts,
            ))
    else:
        missing_info.append("verified_income_proof")

    # 3. Employer Letter
    emp = sources.get("employer_letter", {})
    emp_years = emp.get("employment_years")
    if emp_years is not None:
        emp_sig = _clamp((emp_years - 3.0) / 4.0)
        evidence_list.append(Evidence(
            id="ev_employment_years",
            source="employer_letter",
            field="employment_years",
            value=emp_years,
            signal=emp_sig,
            timestamp=ts,
        ))

    # 4. Stated Income
    si = sources.get("stated_income", {})
    declared_inc = si.get("declared_income")
    if declared_inc is not None:
        decl_sig = _clamp((declared_inc - 65000.0) / 45000.0)
        evidence_list.append(Evidence(
            id="ev_declared_income",
            source="stated_income",
            field="declared_income",
            value=declared_inc,
            signal=decl_sig,
            timestamp=ts,
        ))

    # Cross-source conflict check (> 20% discrepancy)
    if verified_inc and declared_inc and verified_inc > 0:
        pct_diff = abs(declared_inc - verified_inc) / verified_inc
        if pct_diff > 0.20:
            conflicts.append({
                "field": "annual_income",
                "sources": ["stated_income", "bank_statement"],
                "values": {"stated_income": declared_inc, "bank_statement": verified_inc},
                "discrepancy_pct": round(pct_diff * 100, 1),
                "severity": "MAJOR",
            })

    return evidence_list, conflicts, missing_info, dti