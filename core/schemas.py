import hashlib
import json
from typing import Literal
from pydantic import BaseModel, Field


class Evidence(BaseModel):
    id: str
    source: str          # credit_bureau, bank_statement, stated_income, employer_letter
    field: str
    value: float | str | bool
    signal: float        # -1.0 (high default risk) to +1.0 (strong repayment safety)
    timestamp: str
    doc_id: str = "DOC-UNKNOWN"
    doc_hash: str = ""
    version: str = "v1"


class DecisionTrace(BaseModel):
    event_type: Literal["DECISION"] = "DECISION"
    case_id: str
    evidence_used: list[Evidence]
    reasoning_path: list[str]
    conflicts: list[dict]
    missing_info: list[str]
    policy_checks: list[dict]
    risk_score: float = Field(ge=0.0, le=1.0)
    p_default_predicted: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    decision: Literal["APPROVE", "REJECT", "REFER"]
    reliability_snapshot: dict[str, float] = Field(default_factory=dict)
    truthfulness_snapshot: dict[str, float] = Field(default_factory=dict)
    predictiveness_snapshot: dict[str, float] = Field(default_factory=dict)
    outcome: str | None = None
    error_attribution: dict | None = None
    prev_hash: str = "GENESIS"
    trace_hash: str = ""

    def compute_hash(self) -> str:
        # Seals all immutable decision-time fields + prev_hash
        payload = self.model_dump(exclude={"trace_hash", "outcome", "error_attribution"})
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def seal(self, prev_hash: str = "GENESIS") -> "DecisionTrace":
        self.prev_hash = prev_hash
        self.trace_hash = self.compute_hash()
        return self


class OutcomeEvent(BaseModel):
    event_type: Literal["OUTCOME"] = "OUTCOME"
    case_id: str
    decision_trace_hash: str
    outcome: str
    error_attribution: dict | None = None
    prev_hash: str = "GENESIS"
    trace_hash: str = ""

    def compute_hash(self) -> str:
        # Seals outcome and error_attribution into the hash chain
        payload = self.model_dump(exclude={"trace_hash"})
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def seal(self, prev_hash: str = "GENESIS") -> "OutcomeEvent":
        self.prev_hash = prev_hash
        self.trace_hash = self.compute_hash()
        return self