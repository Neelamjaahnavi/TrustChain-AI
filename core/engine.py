import numpy as np
from core.schemas import DecisionTrace
from core.redaction import redact_application
from core.evidence import extract_evidence_and_checks
from core.policy import evaluate_policies
from core.feedback import OutcomeCalibrator, ReliabilityTracker, compute_risk_from_evidence

APPROVAL_RISK_THRESHOLD = 0.48


class TrustChainEngine:
    def __init__(
        self,
        use_policies: bool = True,
        calibrator: OutcomeCalibrator | None = None,
        tracker: ReliabilityTracker | None = None,
    ):
        self.use_policies = use_policies
        self.tracker = tracker
        self.calibrator = calibrator or (tracker.calibrator if tracker else OutcomeCalibrator())

    def decide(
        self,
        raw_app: dict,
        reliabilities: dict[str, float],
        prev_hash: str = "GENESIS",
    ) -> DecisionTrace:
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

        # Step 3: Source-Normalized Reliability-Weighted Risk Score
        risk_score = compute_risk_from_evidence(evidence_list, reliabilities)
        reasoning.append(f"Computed source-normalized risk_score={risk_score:.3f} (threshold={APPROVAL_RISK_THRESHOLD}).")

        # Step 4: Calibrated Default Probability
        p_default = self.calibrator.predict_default_prob(risk_score, conflicts, missing_info)
        reasoning.append(f"Calibrated default probability p_default={p_default:.3f}.")

        # Step 5: Hard Policy Checks
        if self.use_policies:
            policy_checks, forced_decision = evaluate_policies(dti, missing_info, conflicts)
        else:
            policy_checks, forced_decision = [], None

        if forced_decision:
            decision = forced_decision
            reasoning.append(f"Policy override triggered -> {decision}.")
        else:
            decision = "APPROVE" if p_default < APPROVAL_RISK_THRESHOLD else "REJECT"
            reasoning.append(f"Calibrated probability decision -> {decision}.")

        # Step 6: Calibrated Decision Confidence
        mean_rel = float(np.mean([reliabilities.get(ev.source, 0.5) for ev in evidence_list])) if evidence_list else 0.5
        if decision == "APPROVE":
            base_conf = (1.0 - p_default) * (0.75 + 0.25 * mean_rel)
        elif decision == "REJECT":
            base_conf = p_default * (0.75 + 0.25 * mean_rel)
        else:
            base_conf = 1.0 - max(p_default, 1.0 - p_default)

        confidence = round(float(np.clip(base_conf, 0.05, 0.99)), 4)

        truth_snap = dict(self.tracker.truthfulness) if self.tracker else {}
        pred_snap = dict(self.tracker.predictiveness) if self.tracker else {}

        trace = DecisionTrace(
            case_id=clean_app["case_id"],
            evidence_used=evidence_list,
            reasoning_path=reasoning,
            conflicts=conflicts,
            missing_info=missing_info,
            policy_checks=policy_checks,
            risk_score=risk_score,
            p_default_predicted=p_default,
            confidence=confidence,
            decision=decision,
            reliability_snapshot=dict(reliabilities),
            truthfulness_snapshot=truth_snap,
            predictiveness_snapshot=pred_snap,
        )
        return trace.seal(prev_hash=prev_hash)