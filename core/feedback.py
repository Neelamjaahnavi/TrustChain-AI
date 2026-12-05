import hashlib
import json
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
    """Per-source reliability-weighted logistic calibrator with vectorized bootstrap 90% intervals."""

    def __init__(self):
        self.X: list[list[float]] = []
        self.y: list[int] = []
        self.n_samples: int = 0
        self.coef: list[float] | None = None
        self.intercept: float | None = None
        self.boot_coefs: list[list[float]] = []
        self.boot_intercepts: list[float] = []

    @staticmethod
    def featurize(
        evidence_used: list[Evidence],
        reliabilities: dict[str, float],
        conflicts: list[dict],
        missing_info: list[str],
        excluded_source: str | None = None,
    ) -> list[float]:
        src_sigs = aggregate_source_signals(evidence_used, excluded_source=excluded_source)
        weighted_feats = [
            src_sigs.get(s, 0.0) * (0.5 + reliabilities.get(s, 0.5))
            for s in ALL_SOURCES
        ]
        max_gap = max((c.get("discrepancy_pct", 0.0) / 100.0 for c in conflicts), default=0.0)
        has_conflict = 1.0 if conflicts else 0.0
        return weighted_feats + [has_conflict, min(max_gap, 1.5), float(len(missing_info))]

    @staticmethod
    def _prior_logit(feats: list[float]) -> float:
        return (
            -1.45 * feats[0]
            - 1.65 * feats[1]
            - 0.15 * feats[2]
            - 0.45 * feats[3]
            + 0.65 * feats[4]
            + 0.70 * feats[5]
            + 0.15 * feats[6]
            - 0.20
        )

    def _predict_from_feats(self, feats: list[float]) -> float:
        prior_prob = float(1.0 / (1.0 + math.exp(-self._prior_logit(feats))))
        if self.coef is None or self.intercept is None:
            return round(float(np.clip(prior_prob, 0.02, 0.98)), 4)

        logit = float(np.dot(self.coef, feats) + self.intercept)
        learned_prob = float(1.0 / (1.0 + math.exp(-np.clip(logit, -20.0, 20.0))))
        blend = min(1.0, self.n_samples / 60.0)
        prob = (1.0 - blend) * prior_prob + blend * learned_prob
        return round(float(np.clip(prob, 0.02, 0.98)), 4)

    def predict_default_prob(
        self,
        evidence_used: list[Evidence],
        reliabilities: dict[str, float],
        conflicts: list[dict],
        missing_info: list[str],
        excluded_source: str | None = None,
    ) -> float:
        feats = self.featurize(evidence_used, reliabilities, conflicts, missing_info, excluded_source)
        return self._predict_from_feats(feats)

    def predict_interval_90(
        self,
        evidence_used: list[Evidence],
        reliabilities: dict[str, float],
        conflicts: list[dict],
        missing_info: list[str],
        seed_key: str = "default",
    ) -> tuple[list[float], float]:
        """Vectorized bootstrap ensemble + spike-and-slab source-reliability MC 90% interval."""
        seed_int = int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed_int)

        src_sigs = aggregate_source_signals(evidence_used)
        max_gap = max((c.get("discrepancy_pct", 0.0) / 100.0 for c in conflicts), default=0.0)
        has_conflict = 1.0 if conflicts else 0.0
        n_miss = float(len(missing_info))

        n_draws = 80
        blend = min(1.0, self.n_samples / 60.0)
        logit_sigma = 0.82 + 0.38 / math.sqrt(1.0 + self.n_samples / 25.0) + 0.15 * n_miss

        noisy_feats = np.zeros((n_draws, 7), dtype=float)
        for idx_s, s in enumerate(ALL_SOURCES):
            rel = float(np.clip(reliabilities.get(s, 0.5), 0.15, 0.94))
            if s in src_sigs:
                is_clean = rng.random(n_draws) < rel
                shocks = np.where(is_clean, rng.normal(0.0, 0.12, n_draws), rng.normal(0.0, 0.85, n_draws))
                sim_sig = np.clip(src_sigs[s] + shocks, -1.0, 1.0)
            else:
                sim_sig = rng.normal(0.0, 0.55, n_draws)
            noisy_feats[:, idx_s] = sim_sig * (0.5 + rel)

        noisy_feats[:, 4] = has_conflict
        noisy_feats[:, 5] = min(max_gap, 1.5)
        noisy_feats[:, 6] = n_miss

        eps = rng.normal(0.0, logit_sigma, n_draws)
        prior_w = np.array([-1.45, -1.65, -0.15, -0.45, 0.65, 0.70, 0.15])
        p_logits = np.clip(noisy_feats @ prior_w - 0.20 + eps, -20.0, 20.0)
        prior_p = 1.0 / (1.0 + np.exp(-p_logits))

        if self.boot_coefs:
            b_coefs = np.asarray(self.boot_coefs)
            b_ints = np.asarray(self.boot_intercepts)
            b_idx = np.arange(n_draws) % len(b_coefs)
            b_logits = np.clip(np.sum(noisy_feats * b_coefs[b_idx], axis=1) + b_ints[b_idx] + eps, -20.0, 20.0)
            boot_p = 1.0 / (1.0 + np.exp(-b_logits))
            probs = (1.0 - blend) * prior_p + blend * boot_p
        else:
            probs = prior_p

        probs = np.clip(probs, 0.01, 0.99)
        ci_low = round(float(np.percentile(probs, 5)), 4)
        ci_high = round(float(np.percentile(probs, 95)), 4)
        pred_std = round(float(np.std(probs)), 4)
        return [ci_low, ci_high], pred_std

    def get_snapshot(self) -> dict[str, Any]:
        snap: dict[str, Any] = {
            "n_samples": self.n_samples,
            "coef": [round(float(x), 6) for x in self.coef] if self.coef is not None else None,
            "intercept": round(float(self.intercept), 6) if self.intercept is not None else None,
            "boot_coefs": [[round(float(v), 6) for v in row] for row in self.boot_coefs],
            "boot_intercepts": [round(float(v), 6) for v in self.boot_intercepts],
        }
        canonical = json.dumps(snap, sort_keys=True, separators=(",", ":"))
        snap["model_hash"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
        return snap

    @classmethod
    def from_snapshot(cls, snap: dict[str, Any]) -> "OutcomeCalibrator":
        inst = cls()
        if not snap:
            return inst
        inst.n_samples = int(snap.get("n_samples", 0))
        inst.coef = list(snap["coef"]) if snap.get("coef") is not None else None
        inst.intercept = float(snap["intercept"]) if snap.get("intercept") is not None else None
        inst.boot_coefs = [list(r) for r in snap.get("boot_coefs", [])]
        inst.boot_intercepts = list(snap.get("boot_intercepts", []))
        return inst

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
        self.n_samples = len(self.y)

        if self.n_samples >= 12 and len(set(self.y)) == 2 and self.n_samples % 4 == 0:
            X_arr = np.array(self.X)
            y_arr = np.array(self.y)
            clf = LogisticRegression(C=0.6)
            clf.fit(X_arr, y_arr)
            self.coef = clf.coef_[0].tolist()
            self.intercept = float(clf.intercept_[0])

            rng = np.random.default_rng(1000 + self.n_samples)
            b_coefs: list[list[float]] = []
            b_ints: list[float] = []
            for _ in range(20):
                idx = rng.integers(0, self.n_samples, size=self.n_samples)
                if len(set(y_arr[idx])) < 2:
                    continue
                b_clf = LogisticRegression(C=0.6)
                b_clf.fit(X_arr[idx], y_arr[idx])
                b_coefs.append(b_clf.coef_[0].tolist())
                b_ints.append(float(b_clf.intercept_[0]))
            if b_coefs:
                self.boot_coefs = b_coefs
                self.boot_intercepts = b_ints


class ReliabilityTracker:
    def __init__(self, sources: list[str] | None = None):
        self.sources = sources or list(ALL_SOURCES)
        self.alpha_t: dict[str, float] = {s: 2.0 for s in self.sources}
        self.beta_t: dict[str, float] = {s: 2.0 for s in self.sources}
        self.truthfulness: dict[str, float] = {s: 0.5 for s in self.sources}

        self.alpha_p: dict[str, float] = {s: 2.0 for s in self.sources}
        self.beta_p: dict[str, float] = {s: 2.0 for s in self.sources}
        self.predictiveness: dict[str, float] = {s: 0.5 for s in self.sources}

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
        """Read-only Truth-Weighted Counterfactual LOSO attribution + tightened 3-way error taxonomy."""
        outcome_good = actual_outcome == "repaid"
        wrong_approve = trace.decision == "APPROVE" and not outcome_good
        wrong_reject = trace.decision == "REJECT" and outcome_good
        if not (wrong_approve or wrong_reject):
            return None

        pre_rel = dict(trace.reliability_snapshot) if trace.reliability_snapshot else dict(self.reliability)
        pre_truth = dict(trace.truthfulness_snapshot) if trace.truthfulness_snapshot else dict(self.truthfulness)
        eval_cal = (
            OutcomeCalibrator.from_snapshot(trace.calibrator_snapshot)
            if trace.calibrator_snapshot
            else self.calibrator
        )
        src_signals = aggregate_source_signals(trace.evidence_used)

        cf_impacts: dict[str, dict[str, Any]] = {}
        max_raw_shift = 0.0
        any_flipped = False

        for src in src_signals:
            cf_p = eval_cal.predict_default_prob(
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
                untrust_weight = max(0.10, 1.05 - pre_truth.get(src, 0.5))
                blame_score = raw_shift * untrust_weight
                cf_impacts[src] = {
                    "raw_shift": round(raw_shift, 4),
                    "blame_score": round(blame_score, 4),
                    "decision_flipped": flipped,
                    "cf_p_default": cf_p,
                }

        # Tightened 3-Way Error Taxonomy
        has_conflict = len(trace.conflicts) > 0
        untrusted_driver = any(
            pre_truth.get(src, 0.5) < 0.45 and info["raw_shift"] >= 0.05
            for src, info in cf_impacts.items()
        )
        if any_flipped or untrusted_driver or (has_conflict and max_raw_shift >= 0.06) or max_raw_shift >= 0.14:
            error_category = "DATA_CORRUPTION"
        elif 0.38 <= trace.p_default_predicted <= 0.58:
            error_category = "MODEL_THRESHOLD_ERROR"
        else:
            error_category = "IRREDUCIBLE_NOISE"

        if not cf_impacts:
            return {
                "method": "TRUTH_WEIGHTED_COUNTERFACTUAL_LOSO",
                "error_category": error_category,
                "error_type": "FALSE_APPROVE" if wrong_approve else "FALSE_REJECT",
                "top_cause": None,
                "primary_driver": None,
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
        outcome_good = actual_outcome == "repaid"
        trace.outcome = actual_outcome
        trace.error_attribution = self.compute_attribution(trace, actual_outcome, approval_threshold)

        if audit_findings:
            for src, is_truthful in audit_findings.items():
                if src in self.sources:
                    self.update_truthfulness(src, corroborated=is_truthful, weight=0.85)
        else:
            ev_map = {e.id: e.signal for e in trace.evidence_used}
            if "ev_credit_score" in ev_map and "ev_dti_ratio" in ev_map:
                consistent = (ev_map["ev_credit_score"] * ev_map["ev_dti_ratio"]) >= -0.15
                self.update_truthfulness("credit_bureau", corroborated=consistent, weight=0.25)
                self.update_truthfulness("bank_statement", corroborated=consistent, weight=0.25)

        src_signals = aggregate_source_signals(trace.evidence_used)
        for src, sig in src_signals.items():
            self.update(src, sig, outcome_good)

        pre_rel = dict(trace.reliability_snapshot) if trace.reliability_snapshot else dict(self.reliability)
        self.calibrator.update(trace.evidence_used, pre_rel, trace.conflicts, trace.missing_info, outcome_good)
        self.history.append(dict(self.reliability))
        return trace