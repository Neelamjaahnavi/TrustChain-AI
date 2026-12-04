import numpy as np
from core.schemas import DecisionTrace
from core.redaction import redact_application
from core.evidence import extract_evidence_and_checks
from core.policy import evaluate_policies

FIELD_WEIGHTS = {
    "credit_score": 1.3,
    "dti_ratio": 1.4,
    "verified_income": 1.1,
    "employment_years": 0.7,
    "declared_income": 1.0,
}

APPROVAL_RISK_THRESHOLD = 0.48


class TrustChainEngine:
    def __init__(self, use_policies: bool = True):
        self.use_policies = use_policies

    def decide(self, raw_app: dict, reliabilities: dict[str, float]) -> DecisionTrace:
        reasoning: list[str] = []

        # Step 1: PII Redaction
        clean_app, scrubbed = redact_application(raw_app)
        reasoning.append(f"Redacted {len(scrubbed)} PII fields before processing.")

        # Step 2: Evidence Extraction & Conflict/Missing Detection
        evidence_list, conflicts, missing_info, dti = extract_evidence_and_checks(clean_app)
        reasoning.append(
            f"Extracted {len(evidence_list)} evidence items; "
            f"found {len(conflicts)} conflict(s) and {len(missing_info)} missing field(s)."
        )

        # Step 3: Weighted Risk Scoring
        # signal is in [-1 (risk), +1 (safe)]; convert weighted safety to risk_score in [0, 1]
        weighted_safety = 0.0
        total_weight = 0.0
        for ev in evidence_list:
            rel = reliabilities.get(ev.source, 0.5)
            w = FIELD_WEIGHTS.get(ev.field, 1.0)
            weighted_safety += rel * ev.signal * w
            total_weight += rel * w

        if total_weight > 0:
            norm_safety = weighted_safety / total_weight
            risk_score = round(float(np.clip((1.0 - norm_safety) / 2.0, 0.0, 1.0)), 4)
        else:
            risk_score = 0.50

        reasoning.append(f"Computed reliability-weighted risk_score={risk_score:.3f} (threshold={APPROVAL_RISK_THRESHOLD}).")

        # Step 4: Hard Policy Checks
        if self.use_policies:
            policy_checks, forced_decision = evaluate_policies(dti, missing_info, conflicts)
        else:
            policy_checks, forced_decision = [], None

        if forced_decision:
            decision = forced_decision
            reasoning.append(f"Policy override triggered -> {decision}.")
        else:
            decision = "APPROVE" if risk_score < APPROVAL_RISK_THRESHOLD else "REJECT"
            reasoning.append(f"Score-based decision -> {decision}.")

        # Step 5: Confidence Calculation (margin from threshold minus conflict/missing penalties)
        margin = abs(risk_score - APPROVAL_RISK_THRESHOLD) / APPROVAL_RISK_THRESHOLD
        raw_conf = 0.50 + 0.50 * margin
        penalty = 0.14 * len(conflicts) + 0.18 * len(missing_info)
        confidence = round(float(np.clip(raw_conf - penalty, 0.05, 0.99)), 4)

        return DecisionTrace(
            case_id=clean_app["case_id"],
            evidence_used=evidence_list,
            reasoning_path=reasoning,
            conflicts=conflicts,
            missing_info=missing_info,
            policy_checks=policy_checks,
            risk_score=risk_score,
            confidence=confidence,
            decision=decision,
        )