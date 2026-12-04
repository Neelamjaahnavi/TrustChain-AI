import json
from core.redaction import redact_application
from core.engine import TrustChainEngine
from core.feedback import ReliabilityTracker
from core.graph import build_evidence_graph
from core.audit_log import HashChainedAuditLog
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


def test_clean_approval_and_hash_seal():
    tracker = ReliabilityTracker()
    engine = TrustChainEngine(tracker=tracker)
    trace = engine.decide(_sample_app(), tracker.reliability)
    assert isinstance(trace, DecisionTrace)
    assert trace.decision == "APPROVE"
    assert len(trace.trace_hash) == 64
    assert trace.compute_hash() == trace.trace_hash


def test_severe_conflict_attaches_to_income_node_and_refers():
    app = _sample_app()
    app["sources"]["stated_income"]["declared_income"] = 140000.0  # +55.6% > 45%
    trace = TrustChainEngine().decide(app, ReliabilityTracker().reliability)
    assert len(trace.conflicts) == 1
    assert trace.conflicts[0]["severity"] == "SEVERE"
    assert trace.decision == "REFER"
    graph = build_evidence_graph(trace)
    assert graph.has_edge("LN-TEST-1:ev_declared_income", "LN-TEST-1:ev_verified_income")


def test_moderate_conflict_scored_as_graded_risk_feature():
    app = _sample_app()
    app["sources"]["stated_income"]["declared_income"] = 112000.0  # +24.4% (moderate)
    trace = TrustChainEngine().decide(app, ReliabilityTracker().reliability)
    assert trace.conflicts[0]["severity"] == "MODERATE"
    assert any(ev.id == "ev_income_discrepancy" and ev.signal < 0 for ev in trace.evidence_used)


def test_missing_id_triggers_refer():
    trace = TrustChainEngine().decide(_sample_app(id_verified=False), ReliabilityTracker().reliability)
    assert "id_verified" in trace.missing_info
    assert trace.decision == "REFER"


def test_high_dti_triggers_reject():
    app = _sample_app()
    app["sources"]["bank_statement"]["annual_debt"] = 55000.0
    trace = TrustChainEngine().decide(app, ReliabilityTracker().reliability)
    assert trace.decision == "REJECT"


def test_truthfulness_vs_predictiveness_separation():
    tracker = ReliabilityTracker()
    # Employer letter is truthful (agrees with consensus) even if outcome is mixed
    tracker.update_truthfulness("employer_letter", corroborated=True, weight=1.0)
    tracker.update("employer_letter", signal=0.4, outcome_good=False)
    # Stated income repeatedly contradicts bank statements
    tracker.update_truthfulness("stated_income", corroborated=False, weight=1.0)
    tracker.update("stated_income", signal=0.8, outcome_good=False)
    assert tracker.truthfulness["employer_letter"] > tracker.truthfulness["stated_income"]
    assert tracker.reliability["employer_letter"] > tracker.reliability["stated_income"]


def test_counterfactual_loso_attribution_read_only():
    tracker = ReliabilityTracker()
    app = _sample_app()
    app["sources"]["credit_bureau"]["credit_score"] = 660
    app["sources"]["bank_statement"]["verified_income"] = 70000.0
    app["sources"]["bank_statement"]["annual_debt"] = 25200.0  # DTI = 36%
    app["sources"]["employer_letter"]["employment_years"] = 3.0
    app["sources"]["stated_income"]["declared_income"] = 79500.0  # +13.6%

    engine = TrustChainEngine(tracker=tracker)
    trace = engine.decide(app, tracker.reliability)
    assert trace.decision == "APPROVE"

    before_hist = len(tracker.history)
    attr = tracker.compute_attribution(trace, actual_outcome="defaulted")
    assert attr is not None
    assert attr["top_cause"] == "stated_income"
    assert len(tracker.history) == before_hist  # Read-only check


def test_delayed_refer_queue_preserves_hash_chain(tmp_path):
    log = HashChainedAuditLog(str(tmp_path / "refer_chain.jsonl"))
    tracker = ReliabilityTracker()
    engine = TrustChainEngine(tracker=tracker)

    # 1. Decide a REFER case (sealed initially at GENESIS)
    refer_app = _sample_app(case_id="LN-REFER", id_verified=False)
    refer_trace = engine.decide(refer_app, tracker.reliability)
    log.append(refer_trace)

    # 2. Stream another case & its outcome in between
    ok_app = _sample_app(case_id="LN-OK")
    ok_trace = engine.decide(ok_app, tracker.reliability)
    log.append(ok_trace)
    ok_trace = tracker.process_outcome(ok_trace, "repaid")
    log.log_outcome(ok_trace)

    # 3. Resolve the delayed REFER case and append its OUTCOME event
    resolved_refer = tracker.process_outcome(refer_trace, "defaulted")
    log.log_outcome(resolved_refer)

    valid, count = log.verify_chain()
    assert valid is True and count == 4


def test_outcome_tampering_detected_by_verify_chain(tmp_path):
    log_path = tmp_path / "tamper.jsonl"
    log = HashChainedAuditLog(str(log_path))
    tracker = ReliabilityTracker()
    engine = TrustChainEngine(tracker=tracker)

    tr = engine.decide(_sample_app(case_id="LN-T1"), tracker.reliability)
    log.append(tr)
    tr = tracker.process_outcome(tr, "repaid")
    log.log_outcome(tr)

    assert log.verify_chain() == (True, 2)

    # Tamper with the logged outcome on disk
    lines = log_path.read_text(encoding="utf-8").splitlines()
    outcome_obj = json.loads(lines[1])
    outcome_obj["outcome"] = "defaulted"
    lines[1] = json.dumps(outcome_obj)
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    valid, broken_line = log.verify_chain()
    assert valid is False and broken_line == 2