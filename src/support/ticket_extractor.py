"""Task 3: Validated structured ticket extraction with PydanticOutputParser and retry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, Optional

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from llm_client import call_llm, get_client_stats, reset_client_stats
import mock_llm


RAW_TICKETS_PATH = Path("data/raw/tickets.csv")
EXTRACTIONS_OUTPUT_PATH = Path("outputs/ticket_extractions.jsonl")
ROLE_MAP = {"system": "system", "human": "user", "ai": "assistant"}


class TicketRecord(BaseModel):
    """Structured ticket extraction schema validated by Pydantic v2."""

    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def demonstrate_pydantic_validation() -> dict[str, Any]:
    """Run the three hand-made Pydantic validation examples and capture field/error types."""
    coerced = TicketRecord(
        subscriber_id="TP00001",
        category="billing",
        urgency="3",  # type: ignore[arg-type]
        wants_refund=False,
    )

    bad_urgency_errors: list[dict[str, Any]] = []
    try:
        TicketRecord(subscriber_id=None, category="billing", urgency=9, wants_refund=False)
    except ValidationError as exc:
        bad_urgency_errors = [
            {"loc": list(e["loc"]), "type": e["type"], "msg": e["msg"]}
            for e in exc.errors()
        ]

    bad_category_errors: list[dict[str, Any]] = []
    try:
        TicketRecord(subscriber_id=None, category="refund", urgency=2, wants_refund=True)  # type: ignore[arg-type]
    except ValidationError as exc:
        bad_category_errors = [
            {"loc": list(e["loc"]), "type": e["type"], "msg": e["msg"]}
            for e in exc.errors()
        ]

    return {
        "coerced_urgency_value": coerced.urgency,
        "coerced_urgency_type": type(coerced.urgency).__name__,
        "urgency_9_errors": bad_urgency_errors,
        "category_refund_errors": bad_category_errors,
    }


def _classify_first_attempt_failure(raw_reply: str, exc: Exception) -> str:
    """Categorize a first-attempt extraction failure for diagnostic reporting."""
    stripped = raw_reply.strip()
    try:
        parsed_json = json.loads(stripped)
    except json.JSONDecodeError:
        if stripped.startswith("I am unable to extract"):
            return "non_json_unreadable_refusal"
        return "non_json_chatty_prose"

    if isinstance(parsed_json, dict):
        if parsed_json.get("urgency") not in (1, 2, 3, 4, 5):
            return "schema_invalid_urgency"
        if parsed_json.get("category") not in ("billing", "signal", "plan_change", "cancellation", "other"):
            return "schema_invalid_category"
    return f"schema_other:{type(exc).__name__}"


def run_ticket_extraction(
    tickets_path: Path = RAW_TICKETS_PATH,
    output_path: Path = EXTRACTIONS_OUTPUT_PATH,
    max_retries: int = 2,
) -> dict[str, Any]:
    """Extract structured TicketRecord JSON for all 150 tickets with up to 2 validation retries."""
    if not tickets_path.exists():
        raise FileNotFoundError(f"Tickets file not found: {tickets_path}")

    tickets_df = pd.read_csv(tickets_path)
    parser = PydanticOutputParser(pydantic_object=TicketRecord)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "TICKET EXTRACTOR\n"
                "Extract structured fields from the customer support ticket.\n"
                "{format_instructions}",
            ),
            ("human", "{text}"),
        ]
    ).partial(format_instructions=parser.get_format_instructions())

    mock_llm.reset()
    reset_client_stats()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    outcome_counts = {"valid_first_attempt": 0, "valid_after_retry": 0, "manual_review": 0}
    failure_breakdown: dict[str, int] = {}
    valid_records: list[TicketRecord] = []

    with output_path.open("w", encoding="utf-8") as fh:
        for _, row in tickets_df.iterrows():
            ticket_id = str(row["ticket_id"])
            ticket_text = str(row["text"])

            prompt_val = prompt.invoke({"text": ticket_text})
            messages: list[dict[str, str]] = [
                {"role": ROLE_MAP.get(m.type, m.type), "content": str(m.content)}
                for m in prompt_val.to_messages()
            ]

            status = "manual_review"
            parsed_record: Optional[TicketRecord] = None
            attempts_used = 0

            for attempt in range(max_retries + 1):
                attempts_used = attempt + 1
                raw_reply = str(call_llm(messages, temperature=0.0, max_tokens=300))
                try:
                    parsed_record = parser.parse(raw_reply)
                    status = "valid"
                    break
                except (OutputParserException, ValidationError, ValueError) as exc:
                    if attempt == 0:
                        reason = _classify_first_attempt_failure(raw_reply, exc)
                        failure_breakdown[reason] = failure_breakdown.get(reason, 0) + 1
                    messages.append({"role": "assistant", "content": raw_reply})
                    messages.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

            if status == "valid" and parsed_record is not None:
                valid_records.append(parsed_record)
                if attempts_used == 1:
                    outcome_counts["valid_first_attempt"] += 1
                else:
                    outcome_counts["valid_after_retry"] += 1
                record_payload: Optional[dict[str, Any]] = json.loads(parsed_record.model_dump_json())
            else:
                outcome_counts["manual_review"] += 1
                record_payload = None

            line_obj = {
                "ticket_id": ticket_id,
                "status": status,
                "attempts": attempts_used,
                "record": record_payload,
            }
            fh.write(json.dumps(line_obj) + "\n")

    stats = get_client_stats()
    wants_refund_true = sum(1 for rec in valid_records if rec.wants_refund)
    null_subscriber_id = sum(1 for rec in valid_records if rec.subscriber_id is None)

    return {
        "pydantic_demo": demonstrate_pydantic_validation(),
        "total_tickets": int(len(tickets_df)),
        "outcome_counts": outcome_counts,
        "first_attempt_failures_total": int(sum(failure_breakdown.values())),
        "first_attempt_failure_breakdown": failure_breakdown,
        "recovered_rate_limits": stats["recovered_rate_limits"],
        "total_api_calls": stats["total_calls"],
        "valid_records_count": len(valid_records),
        "wants_refund_true_count": wants_refund_true,
        "null_subscriber_id_count": null_subscriber_id,
        "output_path": str(output_path),
    }
