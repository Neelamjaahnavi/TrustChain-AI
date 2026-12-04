import math
from typing import Any
import numpy as np
from sklearn.linear_model import LogisticRegression
from core.schemas import DecisionTrace, Evidence

ALL_SOURCES = ["credit_bureau", "bank_statement", "employer_letter", "stated_income"]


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
    """Per-source reliability-weighted logistic calibrator closing the black-box accuracy gap."""

    def __init__(self):
        self.X: list[list[float]] = []
        self.y: list[int] = []
        self.model: LogisticRegression | None = None

    @staticmethod
    def featurize(
        evidence_used: list[Evidence],
        reliabilities: dict[str, float],
        conflicts: list[dict],
        missing_info: list[str],
        excluded_source: str | None = None,
    ) -> list[float]:
        src_sigs = aggregate_source_signals(evidence_used, excluded_source=excluded_source)
        # Reliability-weighted source signals (0.0 if missing/excluded)
        weighted_feats = [
            src_sigs.get(s, 0.0) * (0.5 + reliabilities.get(s, 0.5))
            for s in ALL_SOURCES
        ]
        max_gap = max((c.get("discrepancy_pct", 0.0) / 100.0 for c in conflicts), default=0.0)
        has_conflict = 1.0 if conflicts else 0.0
        return weighted_feats + [has_conflict, min(max_gap, 1.5), float(len(missing_info))]

    def predict_default_prob(
        self,
        evidence_used: list[Evidence],
        reliabilities: dict[str, float],
        conflicts: list[dict],
        missing_info: list[str],
        excluded_source: str | None = None,
    ) -> float:
        feats = self.featurize(evidence_used, reliabilities, conflicts, missing_info, excluded_source)
        # Domain-informed prior weights: bureau (-1.45), bank (-1.65), employer (-0.15), stated (-0.45)
        prior_logit = (
            -1.45 * feats[0]
            - 1.65 * feats[1]
            - 0.15 * feats[2]
            - 0.45 * feats[3]
            + 0.65 * feats[4]
            + 0.70 * feats[5]
            + 0.15 * feats[6]
            - 0.20
        )
        prior_prob = float(1.0 / (1.0 + math.exp(-prior_logit)))

        if self.model is None:
            return round(float(np.clip(prior_prob, 0.02, 0.98)), 4)

        learned_prob = float(self.model.predict_proba([feats])[0][1])
        blend = min(1.0, len(self.y) / 60.0)
        prob = (1.0 - blend) * prior_prob + blend * learned_prob
        return round(float(np.clip(prob, 0.02, 0.98)), 4)

    def update(
        self,
        evidence_used: list[Evidence],
        reliabilities: dict[str, float],
        conflicts: list[dict],
        missing_info: list[str],
        outcome_good: bool,
    ) -> None:
        self.X.append(self.featurize(evidence_used, reliabilities, conflicts, missing_info))
        self.y.append(0 if outcome_good else 1)
        if len(self.y) >= 12 and len(set(self.y)) == 2 and len(self.y) % 4 == 0:
            clf = LogisticRegression(C=0.6)
            clf.fit(np.array(self.X), np.array(self.y))
            self.model = clf


class ReliabilityTracker:
    def __init__(self, sources: list[str] | None = None):
        self.sources = sources or list(ALL_SOURCES)

        # 1. Truthfulness Beta(alpha_t, beta_t): learned from independent post-loan audits & cross-source checks
        self.alpha_t: dict[str, float] = {s: 2.0 for s in self.sources}
        self.beta_t: dict[str, float] = {s: 2.0 for s in self.sources}
        self.truthfulness: dict[str, float] = {s: 0.5 for s in self.sources}

        # 2. Predictiveness Beta(alpha_p, beta_p): outcome log-likelihood accuracy
        self.alpha_p: dict[str, float] = {s: 2.0 for s in self.sources}
        self.beta_p: dict[str, float] = {s: 2.0 for s in self.sources}
        self.predictiveness: dict[str, float] = {s: 0.5 for s in self.sources}

        # Combined reliability
        self.reliability: dict[str, float] = {s: 0.5 for s in self.sources}
        self.history: list[dict] = []
        self.calibrator = OutcomeCalibrator()

    def _recompute_combined(self, source: str) -> float:
        t_val = self.alpha_t[source] / (self.alpha_t[source] + self.beta_t[source])
        p_val = self.alpha_p[source] / (self.alpha_p[source] + self.beta_p[source])
        self.truthfulness[source] = round(t_val, 4)
        self.predictiveness[source] = round(p_val, 4)
        self.reliability[source] = round(0.65 * t_val + 0.35 * p_val, 4)
        return self.reliability[source]

    def update_truthfulness(self, source: str, corroborated: bool, weight: float = 0.6) -> float:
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
    ) -> dict[str, Any] | None:
        """Read-only Truth-Weighted Counterfactual LOSO attribution + 3-way error taxonomy."""
        outcome_good = actual_outcome == "repaid"
        wrong_approve = trace.decision == "APPROVE" and not outcome_good
        wrong_reject = trace.decision == "REJECT" and outcome_good
        if not (wrong_approve or wrong_reject):
            return None

        pre_rel = dict(trace.reliability_snapshot) if trace.reliability_snapshot else dict(self.reliability)
        pre_truth = dict(trace.truthfulness_snapshot) if trace.truthfulness_snapshot else dict(self.truthfulness)
        src_signals = aggregate_source_signals(trace.evidence_used)

        cf_impacts: dict[str, dict[str, Any]] = {}
        max_raw_shift = 0.0
        any_flipped = False

        for src in src_signals:
            cf_p = self.calibrator.predict_default_prob(
                trace.evidence_used,
                pre_rel,
                trace.conflicts,
                trace.missing_info,
                excluded_source=src,
            )
            raw_shift = (cf_p - trace.p_default_predicted) if wrong_approve else (trace.p_default_predicted - cf_p)
            cf_decision = "APPROVE" if cf_p < approval_threshold else "REJECT"
            flipped = cf_decision != trace.decision

            if raw_shift > 0:
                max_raw_shift = max(max_raw_shift, raw_shift)
                any_flipped = any_flipped or flipped
                # Weight blame inversely by source truthfulness so honest sources aren't scapegoated
                untrust_weight = max(0.10, 1.05 - pre_truth.get(src, 0.5))
                blame_score = raw_shift * untrust_weight
                cf_impacts[src] = {
                    "raw_shift": round(raw_shift, 4),
                    "blame_score": round(blame_score, 4),
                    "decision_flipped": flipped,
                    "cf_p_default": cf_p,
                }

        # 3-Way Error Taxonomy
        has_conflict = len(trace.conflicts) > 0
        if any_flipped or has_conflict or max_raw_shift >= 0.08:
            error_category = "DATA_CORRUPTION"
        elif 0.36 <= trace.p_default_predicted <= 0.60:
            error_category = "MODEL_THRESHOLD_ERROR"
        else:
            error_category = "IRREDUCIBLE_NOISE"

        if not cf_impacts:
            return {
                "method": "TRUTH_WEIGHTED_COUNTERFACTUAL_LOSO",
                "error_category": error_category,
                "error_type": "FALSE_APPROVE" if wrong_approve else "FALSE_REJECT",
                "top_cause": None,
                "decision_flipped_without_source": False,
                "contribution": 0.0,
                "source_deltas": {},
            }

        total_blame = sum(v["blame_score"] for v in cf_impacts.values())
        ranked = sorted(
            cf_impacts.items(),
            key=lambda x: (x[1]["decision_flipped"], x[1]["blame_score"]),
            reverse=True,
        )
        top_src, top_info = ranked[0]
        return {
            "method": "TRUTH_WEIGHTED_COUNTERFACTUAL_LOSO",
            "error_category": error_category,
            "error_type": "FALSE_APPROVE" if wrong_approve else "FALSE_REJECT",
            "top_cause": top_src if error_category == "DATA_CORRUPTION" else None,
            "primary_driver": top_src,
            "decision_flipped_without_source": top_info["decision_flipped"],
            "contribution": round(top_info["blame_score"] / total_blame, 2),
            "source_deltas": {k: v["raw_shift"] for k, v in ranked},
        }

    def process_outcome(
        self,
        trace: DecisionTrace,
        actual_outcome: str,
        audit_findings: dict[str, bool] | None = None,
        approval_threshold: float = 0.48,
    ) -> DecisionTrace:
        """Updates truthfulness (from non-circular audits/consistency), predictiveness, and calibrator."""
        outcome_good = actual_outcome == "repaid"
        trace.outcome = actual_outcome
        trace.error_attribution = self.compute_attribution(trace, actual_outcome, approval_threshold)

        # 1. Non-circular Truthfulness update from post-loan audit findings + independent bureau/bank checks
        if audit_findings:
            for src, is_truthful in audit_findings.items():
                if src in self.sources:
                    self.update_truthfulness(src, corroborated=is_truthful, weight=0.85)
        else:
            # Independent check: does credit_bureau score align with bank_statement DTI?
            ev_map = {e.id: e.signal for e in trace.evidence_used}
            if "ev_credit_score" in ev_map and "ev_dti_ratio" in ev_map:
                consistent = (ev_map["ev_credit_score"] * ev_map["ev_dti_ratio"]) >= -0.15
                self.update_truthfulness("credit_bureau", corroborated=consistent, weight=0.25)
                self.update_truthfulness("bank_statement", corroborated=consistent, weight=0.25)

        # 2. Predictiveness update via log-likelihood ratio
        src_signals = aggregate_source_signals(trace.evidence_used)
        for src, sig in src_signals.items():
            self.update(src, sig, outcome_good)

        # 3. Calibrator update on per-source reliability-weighted features
        pre_rel = dict(trace.reliability_snapshot) if trace.reliability_snapshot else dict(self.reliability)
        self.calibrator.update(trace.evidence_used, pre_rel, trace.conflicts, trace.missing_info, outcome_good)
        self.history.append(dict(self.reliability))
        return trace