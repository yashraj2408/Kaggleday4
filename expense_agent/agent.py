from pydantic import BaseModel

from google.adk.agents import LlmAgent
from google.adk.workflow import Workflow

from . import config
from .nodes import (
    auto_approve,
    classify_amount,
    flag_security_event,
    parse_expense,
    record_outcome,
    request_human_approval,
    security_checkpoint,
)


class RiskAssessment(BaseModel):
    risk_level: str
    risk_factors: list[str]
    summary: str


llm_review = LlmAgent(
    name="llm_review",
    model=config.RISK_REVIEW_MODEL,
    instruction=(
        "You are an expense risk analyst. Review the expense details provided "
        "and assess risk factors such as: unusually high amounts for the "
        "category, suspicious descriptions, out-of-policy spending, or "
        "frequent submitters. Respond with a structured risk assessment "
        "including risk_level (low/medium/high), risk_factors list, and summary."
    ),
    output_schema=RiskAssessment,
)

root_agent = Workflow(
    name="expense_approval_agent",
    edges=[
        ("START", parse_expense),
        (parse_expense, classify_amount),
        (
            classify_amount,
            {
                "auto_approve": auto_approve,
                "needs_review": security_checkpoint,
            },
        ),
        (
            security_checkpoint,
            {
                "clean": llm_review,
                "injection_detected": flag_security_event,
            },
        ),
        (llm_review, request_human_approval),
        (flag_security_event, request_human_approval),
        (request_human_approval, record_outcome),
        (auto_approve, record_outcome),
    ],
)
