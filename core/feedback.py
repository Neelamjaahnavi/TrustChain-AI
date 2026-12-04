import math
import numpy as np
from sklearn.linear_model import LogisticRegression
from core.schemas import DecisionTrace, Evidence


def aggregate_source_signals(evidence_used: list[Evidence], excluded_source: str | None = None) -> dict[str, float]:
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
        prior_logit = 3.2 * (feats[0] - 0.48) + 0.75 * feats[1] + 0.65 * feats[2] + 0.15 * feats[3] - 0.15
        prior_prob = float(1.0 / (1.0 + math.exp(-prior_logit)))

        if self.model is None:
            return round(float(np.clip(prior_prob, 0.02, 0.98)), 4)

        learned_prob = float(self.model.predict_proba([feats])[0][1])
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

        # 1. Truthfulness Beta(alpha_t, beta_t): cross-source corroboration & factual consistency
        self.alpha_t: dict[str, float] = {s: 2.0 for s in self.sources}
        self.beta_t: dict[str, float] = {s: 2.0 for s in self.sources}
        self.truthfulness: dict[str, float] = {s: 0.5 for s in self.sources}

        # 2. Predictiveness Beta(alpha_p, beta_p): outcome log-likelihood accuracy
        self.alpha_p: dict[str, float] = {s: 2.0 for s in self.sources}
        self.beta_p: dict[str, float] = {s: 2.0 for s in self.sources}
        self.predictiveness: dict[str, float] = {s: 0.5 for s in self.sources}

        # Combined effective reliability used for decision weighting
        self.reliability: dict[str, float] = {s: 0.5 for s in self.sources}
        self.history: list[dict] = []
        self.calibrator = OutcomeCalibrator()

    def _recompute_combined(self, source: str) -> float:
        t_val = self.alpha_t[source] / (self.alpha_t[source] + self.beta_t[source])
        p_val = self.alpha_p[source] / (self.alpha_p[source] + self.beta_p[source])
        self.truthfulness[source] = round(t_val, 4)
        self.predictiveness[source] = round(p_val, 4)
        # Weight truthfulness (0.65) + outcome predictiveness (0.35)
        self.reliability[source] = round(0.65 * t_val + 0.35 * p_val, 4)
        return self.reliability[source]

    def update_truthfulness(self, source: str, corroborated: bool, weight: float = 0.5) -> float:
        if corroborated:
            self.alpha_t[source] += weight
        else:
            self.beta_t[source] += weight
        return self._recompute_combined(source)

    def update(self, source: str, signal: float, outcome_good: bool) -> float:
        """Updates outcome predictiveness via log-likelihood ratio."""
        if source not in self.alpha_p:
            self.alpha_t[source] = self.beta_t[source] = 2.0
            self.alpha_p[source] = self.beta_p[source] = 2.0

        p_repaid = float(np.clip(0.5 + 0.45 * signal, 0.05, 0.95))
        p_obs = p_repaid if outcome_good else (1.0 - p_repaid)
        ll_ratio = math.log(p_obs / 0.5)

        if ll_ratio >= 0:
            self.alpha_p[source] += ll_ratio
        else:
            self.beta_p[source] += abs(ll_ratio)

        return self._recompute_combined(source)

    def compute_attribution(
        self,
        trace: DecisionTrace,
        actual_outcome: str,
        approval_threshold: float = 0.48,
    ) -> dict | None:
        """Pure read-only Counterfactual Leave-One-Source-Out (LOSO) attribution."""
        outcome_good = actual_outcome == "repaid"
        wrong_approve = trace.decision == "APPROVE" and not outcome_good
        wrong_reject = trace.decision == "REJECT" and outcome_good
        if not (wrong_approve or wrong_reject):
            return None

        pre_rel = dict(trace.reliability_snapshot) if trace.reliability_snapshot else dict(self.reliability)
        src_signals = aggregate_source_signals(trace.evidence_used)

        cf_impacts: dict[str, dict] = {}
        for src in src_signals:
            cf_risk = compute_risk_from_evidence(trace.evidence_used, pre_rel, excluded_source=src)
            corrective_shift = (cf_risk - trace.risk_score) if wrong_approve else (trace.risk_score - cf_risk)
            cf_decision = "APPROVE" if cf_risk < approval_threshold else "REJECT"
            flipped = cf_decision != trace.decision

            if corrective_shift > 0:
                cf_impacts[src] = {
                    "corrective_shift": round(corrective_shift, 4),
                    "decision_flipped": flipped,
                    "cf_risk": cf_risk,
                }

        if not cf_impacts:
            return None

        total_shift = sum(v["corrective_shift"] for v in cf_impacts.values())
        ranked = sorted(
            cf_impacts.items(),
            key=lambda x: (x[1]["decision_flipped"], x[1]["corrective_shift"]),
            reverse=True,
        )
        top_src, top_info = ranked[0]
        return {
            "method": "COUNTERFACTUAL_LEAVE_ONE_SOURCE_OUT",
            "error_type": "FALSE_APPROVE" if wrong_approve else "FALSE_REJECT",
            "top_cause": top_src,
            "decision_flipped_without_source": top_info["decision_flipped"],
            "contribution": round(top_info["corrective_shift"] / total_shift, 2),
            "source_deltas": {k: v["corrective_shift"] for k, v in ranked},
        }

    def process_outcome(
        self,
        trace: DecisionTrace,
        actual_outcome: str,
        approval_threshold: float = 0.48,
    ) -> DecisionTrace:
        """Updates truthfulness, predictiveness, and calibrator from resolved outcomes."""
        outcome_good = actual_outcome == "repaid"
        trace.outcome = actual_outcome
        trace.error_attribution = self.compute_attribution(trace, actual_outcome, approval_threshold)

        # 1. Update truthfulness from cross-source corroboration
        has_income_conflict = any(c.get("field") == "annual_income" for c in trace.conflicts)
        src_signals = aggregate_source_signals(trace.evidence_used)
        consensus_sign = np.sign(sum(src_signals.values())) if src_signals else 0.0

        for src, sig in src_signals.items():
            if src == "stated_income" and has_income_conflict:
                self.update_truthfulness(src, corroborated=False, weight=0.65)
            elif src == "bank_statement" and has_income_conflict:
                self.update_truthfulness(src, corroborated=True, weight=0.45)
            else:
                agrees_with_consensus = (np.sign(sig) == consensus_sign) or consensus_sign == 0.0
                self.update_truthfulness(src, corroborated=agrees_with_consensus, weight=0.35)

        # 2. Update outcome predictiveness
        for src, sig in src_signals.items():
            self.update(src, sig, outcome_good)

        # 3. Update Platt probability calibrator
        self.calibrator.update(trace.risk_score, trace.conflicts, trace.missing_info, outcome_good)
        self.history.append(dict(self.reliability))
        return trace