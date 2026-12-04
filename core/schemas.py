from typing import Literal
from pydantic import BaseModel, Field


class Evidence(BaseModel):
    id: str
    source: str          # credit_bureau, bank_statement, stated_income, employer_letter
    field: str
    value: float | str | bool
    signal: float        # -1.0 (high default risk) to +1.0 (strong repayment safety)
    timestamp: str


class DecisionTrace(BaseModel):
    case_id: str
    evidence_used: list[Evidence]
    reasoning_path: list[str]
    conflicts: list[dict]
    missing_info: list[str]
    policy_checks: list[dict]
    risk_score: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    decision: Literal["APPROVE", "REJECT", "REFER"]
    outcome: str | None = None
    error_attribution: dict | None = None