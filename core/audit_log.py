from pathlib import Path
from core.schemas import DecisionTrace


class HashChainedAuditLog:
    def __init__(self, path: str = "audit_log.jsonl"):
        self.path = Path(path)

    def last_hash(self) -> str:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return "GENESIS"
        lines = self.path.read_text(encoding="utf-8").strip().splitlines()
        if not lines:
            return "GENESIS"
        last_trace = DecisionTrace.model_validate_json(lines[-1])
        return last_trace.trace_hash or "GENESIS"

    def append(self, trace: DecisionTrace) -> DecisionTrace:
        if not trace.trace_hash:
            trace.seal(prev_hash=self.last_hash())
        with self.path.open("a", encoding="utf-8") as f:
            f.write(trace.model_dump_json() + "\n")
        return trace

    def verify_chain(self) -> tuple[bool, int]:
        if not self.path.exists():
            return True, 0
        lines = self.path.read_text(encoding="utf-8").strip().splitlines()
        expected_prev = "GENESIS"
        for idx, line in enumerate(lines, 1):
            tr = DecisionTrace.model_validate_json(line)
            if tr.prev_hash != expected_prev:
                return False, idx
            if tr.compute_hash() != tr.trace_hash:
                return False, idx
            expected_prev = tr.trace_hash
        return True, len(lines)