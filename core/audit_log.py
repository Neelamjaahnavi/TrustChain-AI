import json
from pathlib import Path
from core.schemas import DecisionTrace, OutcomeEvent


class HashChainedAuditLog:
    def __init__(self, path: str = "audit_log.jsonl"):
        self.path = Path(path)

    def last_hash(self) -> str:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return "GENESIS"
        lines = self.path.read_text(encoding="utf-8").strip().splitlines()
        if not lines:
            return "GENESIS"
        data = json.loads(lines[-1])
        return data.get("trace_hash") or "GENESIS"

    def append(self, record: DecisionTrace | OutcomeEvent) -> DecisionTrace | OutcomeEvent:
        # Always re-seal at append time so delayed REFER resolutions never carry stale prev_hash
        record.seal(prev_hash=self.last_hash())
        with self.path.open("a", encoding="utf-8") as f:
            f.write(record.model_dump_json() + "\n")
        return record

    def log_outcome(self, trace: DecisionTrace) -> OutcomeEvent:
        event = OutcomeEvent(
            case_id=trace.case_id,
            decision_trace_hash=trace.trace_hash,
            outcome=trace.outcome or "unknown",
            error_attribution=trace.error_attribution,
        )
        return self.append(event)  # type: ignore[return-value]

    def verify_chain(self) -> tuple[bool, int]:
        if not self.path.exists():
            return True, 0
        lines = self.path.read_text(encoding="utf-8").strip().splitlines()
        expected_prev = "GENESIS"
        for idx, line in enumerate(lines, 1):
            raw = json.loads(line)
            ev_type = raw.get("event_type", "DECISION")
            rec: DecisionTrace | OutcomeEvent = (
                OutcomeEvent.model_validate(raw)
                if ev_type == "OUTCOME"
                else DecisionTrace.model_validate(raw)
            )
            if rec.prev_hash != expected_prev:
                return False, idx
            if rec.compute_hash() != rec.trace_hash:
                return False, idx
            expected_prev = rec.trace_hash
        return True, len(lines)