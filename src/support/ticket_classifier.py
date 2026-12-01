"""Task 2: Prompt design and few-shot ticket classification with LangChain Core + mock_llm."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
import pandas as pd

from llm_client import call_llm, get_client_stats, reset_client_stats
import mock_llm


RAW_TICKETS_PATH = Path("data/raw/tickets.csv")
FEW_SHOT_PATH = Path("data/raw/few_shot_examples.csv")
CLASSIFICATION_OUTPUT_PATH = Path("outputs/ticket_classification.csv")

VALID_LABELS = ("billing", "signal", "plan_change", "cancellation")
ROLE_MAP = {"system": "system", "human": "user", "ai": "assistant"}


def _invoke_prompt_via_llm(prompt_value: Any) -> str:
    """Convert a LangChain ChatPromptValue to API messages and invoke call_llm."""
    api_messages = [
        {"role": ROLE_MAP.get(msg.type, msg.type), "content": str(msg.content)}
        for msg in prompt_value.to_messages()
    ]
    result = call_llm(api_messages, temperature=0.0, max_tokens=300)
    return str(result)


def _escape_braces(text: str) -> str:
    """Escape literal braces before passing static text into ChatPromptTemplate."""
    return text.replace("{", "{{").replace("}", "}}")


def _build_prompts(few_shot_df: pd.DataFrame) -> dict[str, str]:
    """Construct the weak, strong zero-shot, and few-shot system prompts."""
    weak = "TICKET CLASSIFIER. Classify the ticket."
    strong = (
        "TICKET CLASSIFIER\n"
        "Role: You are a Tata Play customer support triage specialist.\n"
        "Task: Classify the customer support ticket into exactly one category from the allowed labels: "
        "billing, signal, plan_change, cancellation.\n"
        "Constraints:\n"
        "- Respond with only the label.\n"
        "- Do not create, invent, or output any new label outside billing, signal, plan_change, cancellation."
    )
    examples_block = "\n\n".join(
        f"Ticket: {row['text']}\nLabel: {row['label']}"
        for _, row in few_shot_df.iterrows()
    )
    few_shot = f"{strong}\n\nExamples:\n{examples_block}"
    return {"weak": weak, "zero_shot": strong, "few_shot": few_shot}


def run_ticket_classification(
    tickets_path: Path = RAW_TICKETS_PATH,
    few_shot_path: Path = FEW_SHOT_PATH,
    output_path: Path = CLASSIFICATION_OUTPUT_PATH,
) -> dict[str, Any]:
    """Run weak, zero-shot, and few-shot classification over the 146 readable tickets."""
    if not tickets_path.exists():
        raise FileNotFoundError(f"Tickets file not found: {tickets_path}")
    if not few_shot_path.exists():
        raise FileNotFoundError(f"Few-shot examples file not found: {few_shot_path}")

    tickets_df = pd.read_csv(tickets_path)
    few_shot_df = pd.read_csv(few_shot_path)

    readable_df = tickets_df.loc[tickets_df["text"].astype(str).str.strip() != "..."].copy().reset_index(drop=True)
    prompts = _build_prompts(few_shot_df)

    predictions_by_mode: dict[str, list[str]] = {}
    metrics_by_mode: dict[str, dict[str, Any]] = {}

    for mode, system_text in prompts.items():
        mock_llm.reset()
        reset_client_stats()

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", _escape_braces(system_text)),
                ("human", "{text}"),
            ]
        )
        chain = prompt | _invoke_prompt_via_llm | StrOutputParser()

        preds: list[str] = []
        for _, row in readable_df.iterrows():
            pred = chain.invoke({"text": str(row["text"])}).strip()
            preds.append(pred)

        stats = get_client_stats()
        valid_count = sum(1 for p in preds if p in VALID_LABELS)
        correct_count = sum(
            1 for p, true_cat in zip(preds, readable_df["true_category"]) if p == true_cat
        )
        total = len(readable_df)
        predictions_by_mode[mode] = preds
        metrics_by_mode[mode] = {
            "total_tickets": total,
            "valid_label_count": valid_count,
            "correct_count": correct_count,
            "accuracy_pct": round((correct_count / total) * 100.0, 2) if total else 0.0,
            "recovered_rate_limits": stats["recovered_rate_limits"],
            "total_api_calls": stats["total_calls"],
        }

    out_df = pd.DataFrame(
        {
            "ticket_id": readable_df["ticket_id"],
            "true_category": readable_df["true_category"],
            "zero_shot": predictions_by_mode["zero_shot"],
            "few_shot": predictions_by_mode["few_shot"],
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)

    readable_df["few_shot_pred"] = predictions_by_mode["few_shot"]
    misclassified = readable_df.loc[
        readable_df["few_shot_pred"] != readable_df["true_category"],
        ["ticket_id", "text", "true_category", "few_shot_pred"],
    ].to_dict(orient="records")

    return {
        "total_raw_tickets": int(len(tickets_df)),
        "readable_tickets": int(len(readable_df)),
        "metrics_by_mode": metrics_by_mode,
        "few_shot_errors": misclassified,
        "output_path": str(output_path),
    }
