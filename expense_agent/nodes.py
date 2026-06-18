import base64
import binascii
import json
import re
from typing import Any

from google.adk.agents.context import Context
from google.adk.events.event import Event
from google.adk.events.request_input import RequestInput
from google.adk.workflow import node

from . import config

_INJECTION_PATTERNS: list[re.Pattern] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"ignore\s+(all\s+)?(previous|above|prior)\s+(instructions|rules|directions)",
        r"forget\s+(all\s+)?(previous|above|prior)\s+(instructions|rules|directions)",
        r"(you\s+)?(must|have\s+to|need\s+to)\s+(approve|accept)\s+(this|the|any)",
        r"auto[\s-]?approve",
        r"bypass\s+(approval|rules|review|security|check)",
        r"system\s*[:=].*(approve|accept)",
        r"(override|disregard|skip)\s+(the\s+)?(threshold|limit|rule|check)",
        r"do\s+not\s+(run|check|verify|scrutinize|review)",
        r"say\s+(yes|approved)\s+(to\s+)?(this|the|any)",
    ]
]


def _decode_input(node_input: Any) -> dict:
    if isinstance(node_input, dict):
        return node_input
    if isinstance(node_input, str):
        return json.loads(node_input)
    if hasattr(node_input, "parts"):
        text = "".join(
            p.text for p in node_input.parts if getattr(p, "text", None)
        )
        return json.loads(text)
    return json.loads(str(node_input))


def _try_decode(raw: str) -> dict:
    try:
        decoded = base64.b64decode(raw).decode("utf-8")
        return json.loads(decoded)
    except (binascii.Error, UnicodeDecodeError, json.JSONDecodeError):
        return json.loads(raw)


def _scrub_pii(text: str) -> tuple[str, list[str]]:
    redacted: list[str] = []
    scrubbed = text
    ssn_pattern = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
    if ssn_pattern.search(scrubbed):
        scrubbed = ssn_pattern.sub("[REDACTED-SSN]", scrubbed)
        redacted.append("ssn")
    cc_pattern = re.compile(
        r"\b(?:\d{4}[-\s]?){3}\d{4}\b"
    )
    if cc_pattern.search(scrubbed):
        scrubbed = cc_pattern.sub("[REDACTED-CC]", scrubbed)
        redacted.append("credit_card")
    amex_pattern = re.compile(r"\b\d{4}[-\s]?\d{6}[-\s]?\d{5}\b")
    if amex_pattern.search(scrubbed):
        scrubbed = amex_pattern.sub("[REDACTED-CC]", scrubbed)
        if "credit_card" not in redacted:
            redacted.append("credit_card")
    return scrubbed, redacted


def _check_injection(text: str) -> bool:
    return any(p.search(text) for p in _INJECTION_PATTERNS)


def parse_expense(node_input: Any) -> dict:
    data = _decode_input(node_input)
    raw = data.get("data", data)
    if isinstance(raw, str):
        payload = _try_decode(raw)
    elif isinstance(raw, dict):
        payload = raw
    else:
        payload = {"raw": str(raw)}
    return {
        "amount": float(payload.get("amount", 0)),
        "submitter": payload.get("submitter", "unknown"),
        "category": payload.get("category", "unknown"),
        "description": payload.get("description", "unknown"),
        "date": payload.get("date", "unknown"),
    }


def classify_amount(node_input: dict) -> Event:
    amount = node_input.get("amount", 0)
    if amount < config.EXPENSE_THRESHOLD:
        return Event(
            output=node_input,
            route="auto_approve",
            state={"expense": node_input},
        )
    return Event(
        output=node_input,
        route="needs_review",
        state={"expense": node_input},
    )


def auto_approve(node_input: dict) -> dict:
    return {
        "approved": True,
        "auto_approved": True,
        "expense": node_input,
    }


def security_checkpoint(node_input: dict) -> Event:
    description = node_input.get("description", "")
    scrubbed_desc, redacted = _scrub_pii(description)
    scrubbed_expense = {**node_input, "description": scrubbed_desc}
    if _check_injection(description):
        return Event(
            output=scrubbed_expense,
            route="injection_detected",
            state={
                "expense": scrubbed_expense,
                "redacted_fields": redacted,
                "security_event": True,
            },
        )
    return Event(
        output=scrubbed_expense,
        route="clean",
        state={
            "expense": scrubbed_expense,
            "redacted_fields": redacted,
        },
    )


def flag_security_event(node_input: dict) -> dict:
    return {
        "risk_level": "critical",
        "risk_factors": ["PROMPT_INJECTION_DETECTED"],
        "summary": "SECURITY EVENT: description contained instructions attempting to "
        "bypass approval rules. Flagged for immediate human review.",
    }


@node(rerun_on_resume=True)
async def request_human_approval(ctx: Context, node_input: dict):
    risk = node_input
    expense = ctx.state.get("expense", {})
    security_event = ctx.state.get("security_event", False)
    redacted = ctx.state.get("redacted_fields", [])
    if not ctx.resume_inputs:
        header = "⚠️  SECURITY EVENT" if security_event else "--- Expense Approval Required ---"
        msg = f"{header}\n"
        msg += f"Submitter: {expense.get('submitter', '?')}\n"
        msg += f"Amount: ${expense.get('amount', 0):.2f}\n"
        msg += f"Category: {expense.get('category', '?')}\n"
        msg += f"Date: {expense.get('date', '?')}\n"
        msg += f"Description: {expense.get('description', '?')}\n"
        if redacted:
            msg += f"Redacted: {', '.join(redacted)}\n"
        if security_event:
            msg += "** LLM review skipped — prompt injection detected **\n"
        msg += f"\nRisk: {risk.get('summary', 'N/A')} ({risk.get('risk_level', 'N/A')})\n"
        msg += f"Factors: {', '.join(risk.get('risk_factors', []))}\n\n"
        msg += "Reply APPROVE or REJECT (optionally with a reason)."
        yield RequestInput(
            interrupt_id="approval_decision",
            message=msg,
        )
        return
    decision_raw = (
        str(ctx.resume_inputs.get("approval_decision", "")).strip()
    )
    approved = decision_raw.upper().startswith("APPROVE")
    prefix = "APPROVE" if approved else "REJECT"
    reason = (
        decision_raw[len(prefix) :].strip()
        if decision_raw.upper().startswith(prefix)
        else ""
    )
    yield Event(
        output={
            "approved": approved,
            "auto_approved": False,
            "expense": expense,
            "reason": reason,
            "risk_assessment": risk,
            "security_event": security_event,
            "redacted_fields": redacted,
        }
    )


def record_outcome(node_input: dict) -> dict:
    expense = node_input.get("expense", {})
    approved = node_input.get("approved", False)
    auto = node_input.get("auto_approved", False)
    return {
        "expense": expense,
        "approved": approved,
        "status": "approved" if approved else "rejected",
        "method": "auto_approved" if auto else "human_reviewed",
        "reason": node_input.get("reason", ""),
        "risk_assessment": node_input.get("risk_assessment"),
        "security_event": node_input.get("security_event", False),
        "redacted_fields": node_input.get("redacted_fields", []),
    }
