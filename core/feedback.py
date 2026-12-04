from core.schemas import DecisionTrace
from core.engine import FIELD_WEIGHTS


class ReliabilityTracker:
    def __init__(self, sources: list[str] | None = None):
        default_sources = ["credit_bureau", "bank_statement", "employer_letter", "stated_income"]
        self.sources = sources or default_sources
        self.alpha: dict[str, float] = {s: 1.0 for s in self.sources}
        self.beta: dict[str, float] = {s: 1.0 for s in self.sources}
        self.reliability: dict[str, float] = {s: 0.5 for s in self.sources}
        self.history: list[dict] = []

    def update(self, source: str, signal: float, outcome_good: bool) -> float:
        if source not in self.alpha:
            self.alpha[source] = 1.0
            self.beta[source] = 1.0
        agreed = (signal > 0) == outcome_good
        if agreed:
            self.alpha[source] += 1.0
        else:
            self.beta[source] += 1.0
        self.reliability[source] = round(self.alpha[source] / (self.alpha[source] + self.beta[source]), 4)
        return self.reliability[source]

    def process_outcome(self, trace: DecisionTrace, actual_outcome: str) -> DecisionTrace:
        """Updates source reliabilities and computes error attribution if the decision was wrong."""
        outcome_good = actual_outcome == "repaid"
        trace.outcome = actual_outcome

        # Snapshot pre-update reliabilities for fair attribution
        pre_rel = dict(self.reliability)

        # Update each source observed in this trace
        for ev in trace.evidence_used:
            self.update(ev.source, ev.signal, outcome_good)

        self.history.append(dict(self.reliability))

        # Check if decision was wrong (False Approval or False Rejection)
        wrong_approve = trace.decision == "APPROVE" and not outcome_good
        wrong_reject = trace.decision == "REJECT" and outcome_good

        if wrong_approve or wrong_reject:
            # Rank sources by how strongly they pushed toward the wrong decision
            wrong_sign = 1.0 if wrong_approve else -1.0
            pushes: dict[str, float] = {}

            for ev in trace.evidence_used:
                if (ev.signal * wrong_sign) > 0:
                    w = FIELD_WEIGHTS.get(ev.field, 1.0)
                    strength = pre_rel.get(ev.source, 0.5) * abs(ev.signal) * w
                    pushes[ev.source] = pushes.get(ev.source, 0.0) + strength

            total_push = sum(pushes.values())
            if total_push > 0:
                ranked = sorted(pushes.items(), key=lambda x: x[1], reverse=True)
                top_source, top_val = ranked[0]
                trace.error_attribution = {
                    "error_type": "FALSE_APPROVE" if wrong_approve else "FALSE_REJECT",
                    "top_cause": top_source,
                    "contribution": round(top_val / total_push, 2),
                    "source_shares": {k: round(v / total_push, 2) for k, v in ranked},
                }

        return trace