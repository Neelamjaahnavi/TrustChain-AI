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

        # 1. PII Redaction & Sanitized Input Snapshot
        clean_app, scrubbed = redact_application(raw_app)
        reasoning.append(f"Redacted {len(scrubbed)} PII fields before processing.")

        # 2. Evidence Extraction & Conflict/Missing Detection
        evidence_list, conflicts, missing_info, dti = extract_evidence_and_checks(clean_app)
        reasoning.append(
            f"Extracted {len(evidence_list)} evidence items; "
            f"found {len(conflicts)} conflict(s) and {len(missing_info)} missing field(s)."
        )

        # 3. Risk Score & Calibrated Default Probability
        risk_score = compute_risk_from_evidence(evidence_list, reliabilities)
        p_default = self.calibrator.predict_default_prob(evidence_list, reliabilities, conflicts, missing_info)
        reasoning.append(f"Computed risk_score={risk_score:.3f} and calibrated p_default={p_default:.3f}.")

        # 4. Policy Constraints
        if self.use_policies:
            policy_checks, forced_decision = evaluate_policies(dti, missing_info, conflicts)
        else:
            policy_checks, forced_decision = [], None

        if forced_decision:
            decision = forced_decision
            reasoning.append(f"Policy constraint override triggered -> {decision}.")
        else:
            decision = "APPROVE" if p_default < APPROVAL_RISK_THRESHOLD else "REJECT"
            reasoning.append(f"Calibrated probability decision -> {decision} (threshold={APPROVAL_RISK_THRESHOLD}).")

        # 5. Calibrated 90% Interval + Quantitative Information-Value Hints + Flip Counterfactual
        seed_key = f"{clean_app['case_id']}:{self.calibrator.n_samples}"
        ci_90, pred_std = self.calibrator.predict_interval_90(
            evidence_list, reliabilities, conflicts, missing_info, seed_key=seed_key
        )
        ci_width = round(ci_90[1] - ci_90[0], 4)

        flip_cf = {"flippable_by_single_source": False, "source": None, "counterfactual_decision": decision}
        for src in sorted({ev.source for ev in evidence_list}):
            cf_p = self.calibrator.predict_default_prob(
                evidence_list, reliabilities, conflicts, missing_info, excluded_source=src
            )
            cf_dec = "APPROVE" if cf_p < APPROVAL_RISK_THRESHOLD else "REJECT"
            if cf_dec != decision and decision in ("APPROVE", "REJECT"):
                flip_cf = {
                    "flippable_by_single_source": True,
                    "source": src,
                    "counterfactual_p_default": cf_p,
                    "counterfactual_decision": cf_dec,
                }
                break

        # Quantitative Information-Value Hints (counterfactual impact of resolving gaps/conflicts)
        info_hints = []
        if missing_info:
            resolved_ci, _ = self.calibrator.predict_interval_90(
                evidence_list, reliabilities, conflicts, [], seed_key=f"{seed_key}:nomiss"
            )
            width_drop = round(max(0.0, ci_width - (resolved_ci[1] - resolved_ci[0])), 4)
            for m_field in missing_info:
                info_hints.append({
                    "field": m_field,
                    "expected_ci_width_reduction": width_drop,
                    "clears_policy_gate": "MANDATORY_DOCS_PRESENT",
                })
        if conflicts:
            no_conf_p = self.calibrator.predict_default_prob(evidence_list, reliabilities, [], missing_info)
            p_shift = round(abs(p_default - no_conf_p), 4)
            info_hints.append({
                "field": "tax_transcript_verification",
                "expected_p_default_shift": p_shift,
                "resolves_conflict_pct": conflicts[0]["discrepancy_pct"],
            })

        uncertainty_block = {
            "interval_method": "bootstrap_reliability_mc_90",
            "p_default_mean": p_default,
            "p_default_ci_90": ci_90,
            "predictive_std": pred_std,
            "information_value_hints": info_hints,
            "decision_flip_counterfactual": flip_cf,
        }

        # 6. Calibrated Selective-Prediction Confidence
        margin = abs(p_default - APPROVAL_RISK_THRESHOLD) / APPROVAL_RISK_THRESHOLD
        mean_rel = float(np.mean([reliabilities.get(ev.source, 0.5) for ev in evidence_list])) if evidence_list else 0.5
        if decision in ("APPROVE", "REJECT"):
            raw_conf = (0.45 + 0.55 * min(1.0, margin)) * (0.75 + 0.25 * mean_rel) - 0.12 * len(conflicts)
        else:
            raw_conf = 0.25
        confidence = round(float(np.clip(raw_conf, 0.05, 0.99)), 4)

        truth_snap = dict(self.tracker.truthfulness) if self.tracker else {}
        pred_snap = dict(self.tracker.predictiveness) if self.tracker else {}

        trace = DecisionTrace(
            case_id=clean_app["case_id"],
            sanitized_inputs=clean_app,
            evidence_used=evidence_list,
            reasoning_path=reasoning,
            uncertainty=uncertainty_block,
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
            calibrator_snapshot=self.calibrator.get_snapshot(),
        )
        return trace.seal(prev_hash=prev_hash)

    def replay_decision(self, trace: DecisionTrace) -> bool:
        """Deterministically replays a trace using its stored calibrator & reliability snapshots."""
        if not trace.sanitized_inputs:
            return False
        replay_tracker = ReliabilityTracker()
        replay_tracker.truthfulness = dict(trace.truthfulness_snapshot)
        replay_tracker.predictiveness = dict(trace.predictiveness_snapshot)
        replay_tracker.reliability = dict(trace.reliability_snapshot)
        replay_tracker.calibrator = OutcomeCalibrator.from_snapshot(trace.calibrator_snapshot)

        replay_engine = TrustChainEngine(use_policies=self.use_policies, tracker=replay_tracker)
        replayed = replay_engine.decide(
            trace.sanitized_inputs,
            trace.reliability_snapshot,
            prev_hash=trace.prev_hash,
        )
        return (
            replayed.decision == trace.decision
            and replayed.risk_score == trace.risk_score
            and replayed.p_default_predicted == trace.p_default_predicted
            and replayed.uncertainty == trace.uncertainty
            and replayed.trace_hash == trace.trace_hash
        )