import json
from core.redaction import redact_application
from core.engine import TrustChainEngine
from core.feedback import ReliabilityTracker
from core.graph import build_evidence_graph
from core.audit_log import HashChainedAuditLog
from core.schemas import DecisionTrace
from eval.run_eval import evaluate_single_seed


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


def test_clean_approval_uncertainty_and_replay():
    tracker = ReliabilityTracker()
    engine = TrustChainEngine(tracker=tracker)
    trace = engine.decide(_sample_app(), tracker.reliability)
    assert isinstance(trace, DecisionTrace)
    assert trace.decision == "APPROVE"
    assert len(trace.uncertainty["p_default_ci_90"]) == 2
    assert engine.replay_decision(trace) is True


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


def test_non_circular_truthfulness_from_post_loan_audit():
    tracker = ReliabilityTracker()
    findings = {
        "credit_bureau": True,
        "bank_statement": True,
        "employer_letter": True,
        "stated_income": False,
    }
    for src, ok in findings.items():
        tracker.update_truthfulness(src, corroborated=ok, weight=1.0)
    assert tracker.truthfulness["employer_letter"] > tracker.truthfulness["stated_income"]


def test_truth_weighted_loso_and_three_way_taxonomy():
    tracker = ReliabilityTracker()
    tracker.update_truthfulness("stated_income", corroborated=False, weight=2.0)

    app = _sample_app()
    app["sources"]["credit_bureau"]["credit_score"] = 640
    app["sources"]["bank_statement"]["verified_income"] = 95000.0
    app["sources"]["bank_statement"]["annual_debt"] = 38000.0  # DTI = 40%
    app["sources"]["employer_letter"]["employment_years"] = 3.0
    app["sources"]["stated_income"]["declared_income"] = 108000.0  # +13.7% sub-threshold inflation

    engine = TrustChainEngine(tracker=tracker)
    trace = engine.decide(app, tracker.reliability)
    assert trace.decision == "APPROVE"

    attr = tracker.compute_attribution(trace, actual_outcome="defaulted")
    assert attr is not None
    assert attr["error_category"] == "DATA_CORRUPTION"
    assert attr["primary_driver"] == "stated_income"


def test_delayed_refer_queue_preserves_hash_chain(tmp_path):
    log = HashChainedAuditLog(str(tmp_path / "refer_chain.jsonl"))
    tracker = ReliabilityTracker()
    engine = TrustChainEngine(tracker=tracker)

    refer_trace = engine.decide(_sample_app(case_id="LN-REFER", id_verified=False), tracker.reliability)
    log.append(refer_trace)

    ok_trace = engine.decide(_sample_app(case_id="LN-OK"), tracker.reliability)
    log.append(ok_trace)
    ok_trace = tracker.process_outcome(ok_trace, "repaid")
    log.log_outcome(ok_trace)

    resolved_refer = tracker.process_outcome(refer_trace, "defaulted")
    log.log_outcome(resolved_refer)

    assert log.verify_chain() == (True, 4)


def test_outcome_tampering_detected_by_verify_chain(tmp_path):
    log_path = tmp_path / "tamper.jsonl"
    log = HashChainedAuditLog(str(log_path))
    tracker = ReliabilityTracker()
    engine = TrustChainEngine(tracker=tracker)

    tr = engine.decide(_sample_app(case_id="LN-T1"), tracker.reliability)
    log.append(tr)
    tr = tracker.process_outcome(tr, "repaid")
    log.log_outcome(tr)

    lines = log_path.read_text(encoding="utf-8").splitlines()
    outcome_obj = json.loads(lines[1])
    outcome_obj["outcome"] = "defaulted"
    lines[1] = json.dumps(outcome_obj)
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    assert log.verify_chain() == (False, 2)


def test_holdout_eval_is_leak_free():
    metrics, sel_rows, hist_df = evaluate_single_seed(seed=7, n_warmup=60, n_test=60)
    assert len(hist_df) == 60
    assert "TrustChain (Audit + Feedback)" in metrics
    assert len(sel_rows) > 0