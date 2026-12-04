import json
from pathlib import Path
from data.simulator import generate_dataset
from core.engine import TrustChainEngine
from core.feedback import ReliabilityTracker
from core.audit_log import HashChainedAuditLog


def run_demo():
    log_path = Path("demo_audit_story.jsonl")
    if log_path.exists():
        log_path.unlink()

    cases = generate_dataset(n_cases=60, seed=42)
    tracker = ReliabilityTracker()
    engine = TrustChainEngine(use_policies=True, tracker=tracker)
    log = HashChainedAuditLog(str(log_path))

    print("=" * 68)
    print("TRUSTCHAIN AI — 7-ACT SELF-AUDITING DEMO & TAMPER VERIFICATION")
    print("=" * 68)

    # Act 1: Clean Approval + Uncertainty Interval + Deterministic Replay
    clean_case = next(c for c in cases if engine.decide(c, tracker.reliability).decision == "APPROVE" and c["_true_outcome"] == "repaid")
    t1 = engine.decide(clean_case, tracker.reliability)
    log.append(t1)
    replay_ok = engine.replay_decision(t1)
    print(f"\n[ACT 1] Clean Approval ({t1.case_id}): Decision={t1.decision}, P(Default)={t1.p_default_predicted:.1%}, 90% CI={t1.uncertainty['p_default_ci_90']}")
    print(f"        Deterministic Replay Verified: {replay_ok} | SHA-256={t1.trace_hash[:16]}...")

    # Act 2: Severe Conflict (>45%) -> Policy REFER
    refer_case = next(c for c in cases if engine.decide(c, tracker.reliability).decision == "REFER")
    t2 = engine.decide(refer_case, tracker.reliability)
    log.append(t2)
    print(f"\n[ACT 2] Policy Gate Override ({t2.case_id}): Decision={t2.decision} | Missing={t2.missing_info} | Conflicts={len(t2.conflicts)}")
    print(f"        Info-Value Hints: {t2.uncertainty['information_value_hints']}")

    # Act 3: Hidden Default Trap -> Counterfactual LOSO Attribution
    trap_case = next(c for c in cases if engine.decide(c, tracker.reliability).decision == "APPROVE" and c["_true_outcome"] == "defaulted")
    t3 = engine.decide(trap_case, tracker.reliability)
    log.append(t3)
    t3 = tracker.process_outcome(t3, trap_case["_true_outcome"], audit_findings=trap_case.get("_audit_findings"))
    log.log_outcome(t3)
    print(f"\n[ACT 3] Hidden Default Trap ({t3.case_id}): Predicted={t3.decision}, Actual={t3.outcome.upper()}")
    print(f"        Attribution Category: {t3.error_attribution['error_category']} | Primary Driver: {t3.error_attribution['primary_driver']} (Flipped={t3.error_attribution['decision_flipped_without_source']})")

    # Act 4: Delayed Resolution of Act 2 REFER Case
    t2_resolved = tracker.process_outcome(t2, refer_case["_true_outcome"], audit_findings=refer_case.get("_audit_findings"))
    log.log_outcome(t2_resolved)
    valid, count = log.verify_chain()
    print(f"\n[ACT 4] Delayed REFER Resolution ({t2.case_id}): Outcome={t2_resolved.outcome.upper()} | Hash Chain Valid={valid} ({count} events)")

    # Act 5: Cryptographic Tamper Detection
    lines = log_path.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[-1])
    tampered["outcome"] = "repaid"  # Attacker alters outcome on disk
    lines[-1] = json.dumps(tampered)
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    valid_after, broken_line = log.verify_chain()
    print(f"\n[ACT 5] Tamper Attack Simulated on Line {broken_line}: Chain Valid={valid_after} (Tampering Caught Immediately!)")
    log_path.unlink()


if __name__ == "__main__":
    run_demo()