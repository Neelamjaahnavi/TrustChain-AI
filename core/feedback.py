import math
import numpy as np
from sklearn.linear_model import LogisticRegression
from core.schemas import DecisionTrace, Evidence


def aggregate_source_signals(evidence_used: list[Evidence], excluded_source: str | None = None) -> dict[str, float]:
    """Aggregates signals per source (mean) so multi-item sources are not double-weighted."""
    grouped: dict[str, list[float]] = {}
    for ev in evidence_used:
        if excluded_source and ev.source == excluded_source:
            continue
        grouped.setdefault(ev.source, []).append(ev.signal)
    return {src: float(np.mean(vals)) for src, vals in grouped.items()}


def compute_risk_from_evidence(
    evidence_used: list[Evidence],
    reliabilities: dict[str, float],
    excluded_source: str | None = None,
) -> float:
    src_signals = aggregate_source_signals(evidence_used, excluded_source=excluded_source)
    weighted_safety = 0.0
    total_weight = 0.0
    for src, sig in src_signals.items():
        rel = reliabilities.get(src, 0.5)
        weighted_safety += rel * sig
        total_weight += rel
    if total_weight <= 0:
        return 0.50
    norm_safety = weighted_safety / total_weight
    return round(float(np.clip((1.0 - norm_safety) / 2.0, 0.0, 1.0)), 4)


class OutcomeCalibrator:
    """Online Platt-style logistic calibrator mapping (risk_score, conflict_gap, missing) -> P(default)."""

    def __init__(self):
        self.X: list[list[float]] = []
        self.y: list[int] = []
        self.model: LogisticRegression | None = None

    @staticmethod
    def featurize(risk_score: float, conflicts: list[dict], missing_info: list[str]) -> list[float]:
        max_gap = max((c.get("discrepancy_pct", 0.0) / 100.0 for c in conflicts), default=0.0)
        has_conflict = 1.0 if conflicts else 0.0
        return [risk_score, has_conflict, min(max_gap, 1.5), float(len(missing_info))]

    def predict_default_prob(self, risk_score: float, conflicts: list[dict], missing_info: list[str]) -> float:
        feats = self.featurize(risk_score, conflicts, missing_info)
        # Prior logistic mapping calibrated to domain base rate (~42% default)
        prior_logit = 3.2 * (feats[0] - 0.48) + 0.85 * feats[1] + 0.55 * feats[2] + 0.15 * feats[3] - 0.15
        prior_prob = float(1.0 / (1.0 + math.exp(-prior_logit)))

        if self.model is None:
            return round(float(np.clip(prior_prob, 0.02, 0.98)), 4)

        learned_prob = float(self.model.predict_proba([feats])[0][1])
        # Smooth shrinkage blend as sample size grows
        blend = min(1.0, len(self.y) / 80.0)
        prob = (1.0 - blend) * prior_prob + blend * learned_prob
        return round(float(np.clip(prob, 0.02, 0.98)), 4)

    def update(self, risk_score: float, conflicts: list[dict], missing_info: list[str], outcome_good: bool) -> None:
        self.X.append(self.featurize(risk_score, conflicts, missing_info))
        self.y.append(0 if outcome_good else 1)
        if len(self.y) >= 12 and len(set(self.y)) == 2 and len(self.y) % 4 == 0:
            clf = LogisticRegression(C=1.0)
            clf.fit(np.array(self.X), np.array(self.y))
            self.model = clf


class ReliabilityTracker:
    def __init__(self, sources: list[str] | None = None):
        default_sources = ["credit_bureau", "bank_statement", "employer_letter", "stated_income"]
        self.sources = sources or default_sources
        self.alpha: dict[str, float] = {s: 2.0 for s in self.sources}
        self.beta: dict[str, float] = {s: 2.0 for s in self.sources}
        self.reliability: dict[str, float] = {s: 0.5 for s in self.sources}
        self.history: list[dict] = []
        self.calibrator = OutcomeCalibrator()

    def update(self, source: str, signal: float, outcome_good: bool) -> float:
        """Likelihood-ratio Bayesian update using signal magnitude (replaces binary sign match)."""
        if source not in self.alpha:
            self.alpha[source] = 2.0
            self.beta[source] = 2.0

        # Map signal [-1, +1] to source's implied repayment probability [0.05, 0.95]
        p_repaid = float(np.clip(0.5 + 0.45 * signal, 0.05, 0.95))
        p_obs = p_repaid if outcome_good else (1.0 - p_repaid)

        # Log-likelihood gain/loss relative to uninformative 0.50 baseline
        ll_ratio = math.log(p_obs / 0.5)
        if ll_ratio >= 0:
            self.alpha[source] += ll_ratio
        else:
            self.beta[source] += abs(ll_ratio)

        self.reliability[source] = round(self.alpha[source] / (self.alpha[source] + self.beta[source]), 4)
        return self.reliability[source]

    def process_outcome(
        self,
        trace: DecisionTrace,
        actual_outcome: str,
        approval_threshold: float = 0.48,
    ) -> DecisionTrace:
        """Updates source reliabilities, calibrator, and runs Counterfactual LOSO error attribution."""
        outcome_good = actual_outcome == "repaid"
        trace.outcome = actual_outcome

        pre_rel = dict(trace.reliability_snapshot) if trace.reliability_snapshot else dict(self.reliability)

        # Update source reliabilities using aggregated per-source signals
        src_signals = aggregate_source_signals(trace.evidence_used)
        for src, sig in src_signals.items():
            self.update(src, sig, outcome_good)

        # Update outcome probability calibrator
        self.calibrator.update(trace.risk_score, trace.conflicts, trace.missing_info, outcome_good)
        self.history.append(dict(self.reliability))

        # Counterfactual Leave-One-Source-Out (LOSO) Error Attribution
        wrong_approve = trace.decision == "APPROVE" and not outcome_good
        wrong_reject = trace.decision == "REJECT" and outcome_good

        if wrong_approve or wrong_reject:
            cf_impacts: dict[str, dict] = {}
            for src in src_signals:
                cf_risk = compute_risk_from_evidence(trace.evidence_used, pre_rel, excluded_source=src)
                # Corrective shift: for FALSE_APPROVE we needed higher risk; for FALSE_REJECT lower risk
                corrective_shift = (cf_risk - trace.risk_score) if wrong_approve else (trace.risk_score - cf_risk)
                cf_decision = "APPROVE" if cf_risk < approval_threshold else "REJECT"
                flipped = cf_decision != trace.decision

                if corrective_shift > 0:
                    cf_impacts[src] = {
                        "corrective_shift": round(corrective_shift, 4),
                        "decision_flipped": flipped,
                        "cf_risk": cf_risk,
                    }

            if cf_impacts:
                total_shift = sum(v["corrective_shift"] for v in cf_impacts.values())
                ranked = sorted(
                    cf_impacts.items(),
                    key=lambda x: (x[1]["decision_flipped"], x[1]["corrective_shift"]),
                    reverse=True,
                )
                top_src, top_info = ranked[0]
                trace.error_attribution = {
                    "method": "COUNTERFACTUAL_LEAVE_ONE_SOURCE_OUT",
                    "error_type": "FALSE_APPROVE" if wrong_approve else "FALSE_REJECT",
                    "top_cause": top_src,
                    "decision_flipped_without_source": top_info["decision_flipped"],
                    "contribution": round(top_info["corrective_shift"] / total_shift, 2),
                    "source_deltas": {k: v["corrective_shift"] for k, v in ranked},
                }

        return trace