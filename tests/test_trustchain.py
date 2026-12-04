from core.redaction import redact_application
from core.engine import TrustChainEngine
from core.feedback import ReliabilityTracker
from core.graph import build_evidence_graph
from core.schemas import DecisionTrace


def _sample_app(**overrides):
    app = {
        "case_id": "LN-TEST-1",
        "timestamp": "2026-12-04T10:00:00",
        "applicant_name": "Ravi Kumar",
        "ssn": "123-45-6789",
        "email": "ravi@example.com",
        "id_verified": True,
        "sources": {
            "credit_bureau": {"credit_score": 760},
            "bank_statement": {"verified_income": 90000.0, "annual_debt": 20000.0},
            "employer_letter": {"employment_years": 5.0},
            "stated_income": {"declared_income": 92000.0},
        },
        "_true_outcome": "repaid",
    }
    app.update(overrides)
    return app


def test_pii_redaction():
    cleaned, scrubbed = redact_application(_sample_app())
    assert "applicant_name" in scrubbed
    assert cleaned["ssn"] == "<REDACTED_SSN>"
    assert cleaned["email"] == "<REDACTED_EMAIL>"
    assert "_true_outcome" not in cleaned


def test_clean_approval_and_schema_validation():
    engine = TrustChainEngine()
    tracker = ReliabilityTracker()
    trace = engine.decide(_sample_app(), tracker.reliability)
    assert isinstance(trace, DecisionTrace)
    assert trace.decision == "APPROVE"
    assert len(trace.conflicts) == 0


def test_major_conflict_triggers_refer():
    app = _sample_app()
    app["sources"]["stated_income"]["declared_income"] = 140000.0  # >20% above 90k
    trace = TrustChainEngine().decide(app, ReliabilityTracker().reliability)
    assert len(trace.conflicts) == 1
    assert trace.decision == "REFER"


def test_missing_id_triggers_refer():
    trace = TrustChainEngine().decide(_sample_app(id_verified=False), ReliabilityTracker().reliability)
    assert "id_verified" in trace.missing_info
    assert trace.decision == "REFER"


def test_high_dti_triggers_reject():
    app = _sample_app()
    app["sources"]["bank_statement"]["annual_debt"] = 55000.0  # DTI = 61.1% > 50%
    trace = TrustChainEngine().decide(app, ReliabilityTracker().reliability)
    assert trace.decision == "REJECT"


def test_evidence_graph_construction():
    trace = TrustChainEngine().decide(_sample_app(), ReliabilityTracker().reliability)
    graph = build_evidence_graph(trace)
    assert graph.number_of_nodes() >= 6
    assert graph.number_of_edges() >= 5


def test_reliability_update_and_error_attribution():
    tracker = ReliabilityTracker()
    initial = tracker.reliability["stated_income"]
    updated = tracker.update("stated_income", signal=0.8, outcome_good=False)
    assert updated < initial

    # Borderline approval driven primarily by inflated (yet <20% conflict) stated income
    app = _sample_app()
    app["sources"]["credit_bureau"]["credit_score"] = 660
    app["sources"]["bank_statement"]["verified_income"] = 70000.0
    app["sources"]["bank_statement"]["annual_debt"] = 25200.0  # DTI = 36% (neutral)
    app["sources"]["employer_letter"]["employment_years"] = 3.0  # neutral
    app["sources"]["stated_income"]["declared_income"] = 83000.0  # +18.6% inflation

    trace = TrustChainEngine().decide(app, tracker.reliability)
    assert trace.decision == "APPROVE"

    trace = tracker.process_outcome(trace, actual_outcome="defaulted")
    assert trace.error_attribution is not None
    assert trace.error_attribution["error_type"] == "FALSE_APPROVE"
    assert trace.error_attribution["top_cause"] == "stated_income"