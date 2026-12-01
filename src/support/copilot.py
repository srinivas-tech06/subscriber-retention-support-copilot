"""Task 5: Integrated Retention Copilot combining Part A SQLite, Part B model, Part C segments, and Part D RAG."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import Any, Literal, Optional

import joblib
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
import pandas as pd
from pydantic import BaseModel, ValidationError

from llm_client import call_llm, get_client_stats, reset_client_stats
import mock_llm
from src.churn.feature_engineering import (
    OBSERVATION_CUTOFF,
    PRODUCTION_FEATURES,
    WINDOW_START,
    compute_churn_feature_frame,
)
from src.support.policy_rag import POLICIES_DIR, PolicyRAG


DB_PATH = Path("data/tataplay.db")
CHURN_MODEL_PATH = Path("outputs/churn_model.joblib")
RETENTION_PRIORITY_PATH = Path("outputs/retention_priority.csv")
SEGMENTS_PATH = Path("outputs/segments.csv")
BRIEFS_OUTPUT_PATH = Path("outputs/retention_briefs.jsonl")


class RetentionBrief(BaseModel):
    """Structured retention brief validated by Pydantic v2."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def derive_risk_band(churn_probability: float) -> Literal["High", "Medium", "Low"]:
    """Map predicted churn probability to High (>=0.40), Medium (>=0.20), or Low."""
    if churn_probability >= 0.40:
        return "High"
    if churn_probability >= 0.20:
        return "Medium"
    return "Low"


def expected_rule_key(risk_band: str, tenure_months: int, failed_recharges_6m: int) -> str:
    """Return the canonical retention rule bucket dictated by retention_offers_policy.txt."""
    if risk_band == "High" and failed_recharges_6m >= 3:
        return "setup_call_and_grace"
    if risk_band == "High" and tenure_months >= 12:
        return "loyalty_discount_15pct"
    if risk_band == "High":
        return "free_addon_2m"
    return "no_offer"


def _action_matches_rule(rule_key: str, action: str) -> bool:
    """Check whether recommended_action satisfies the expected policy rule wording."""
    low = action.lower()
    if rule_key == "setup_call_and_grace":
        return "auto-renew setup call" in low and "grace extension" in low
    if rule_key == "loyalty_discount_15pct":
        return "15 percent" in low and "loyalty discount" in low
    if rule_key == "free_addon_2m":
        return "free add-on pack" in low and "2 months" in low
    return "no retention offer applies" in low


def _load_subscriber_from_sqlite(
    subscriber_id: str,
    db_path: Path = DB_PATH,
) -> tuple[int, int, pd.DataFrame, pd.DataFrame]:
    """Query subscriber row, SQL tenure/failed counts, and recharge history from SQLite."""
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite database not found: {db_path}")

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        agg_row = conn.execute(
            """
            SELECT
                s.tenure_months,
                COALESCE(SUM(CASE
                    WHEN r.status = 'failed'
                     AND r.recharge_date BETWEEN ? AND ?
                    THEN 1 ELSE 0
                END), 0) AS n_failed_6m
            FROM subscribers AS s
            LEFT JOIN recharges AS r
                ON s.subscriber_id = r.subscriber_id
            WHERE s.subscriber_id = ?
            GROUP BY s.subscriber_id, s.tenure_months;
            """,
            (WINDOW_START, OBSERVATION_CUTOFF, subscriber_id),
        ).fetchone()
        if agg_row is None:
            raise ValueError(f"Subscriber {subscriber_id!r} not found in SQLite database.")

        subs_df = pd.read_sql_query(
            "SELECT * FROM subscribers WHERE subscriber_id = ?;",
            conn,
            params=(subscriber_id,),
        )
        rech_df = pd.read_sql_query(
            "SELECT * FROM recharges WHERE subscriber_id = ?;",
            conn,
            params=(subscriber_id,),
        )
    finally:
        conn.close()

    return int(agg_row["tenure_months"]), int(agg_row["n_failed_6m"]), subs_df, rech_df


def _validate_brief_consistency(
    brief: RetentionBrief,
    expected_subscriber_id: str,
    expected_risk_band: str,
    rule_key: str,
    valid_policy_files: set[str],
) -> None:
    """Enforce semantic consistency checks beyond Pydantic schema validation."""
    if brief.subscriber_id != expected_subscriber_id:
        raise ValueError(
            f"Subscriber ID mismatch: expected {expected_subscriber_id!r}, got {brief.subscriber_id!r}."
        )
    if brief.risk_band != expected_risk_band:
        raise ValueError(
            f"Risk band mismatch: expected {expected_risk_band!r}, got {brief.risk_band!r}."
        )
    if brief.policy_source not in valid_policy_files:
        raise ValueError(f"policy_source {brief.policy_source!r} is not an existing policy file.")
    if brief.policy_source != "retention_offers_policy.txt":
        raise ValueError(
            f"Expected policy_source 'retention_offers_policy.txt', got {brief.policy_source!r}."
        )
    if not _action_matches_rule(rule_key, brief.recommended_action):
        raise ValueError(
            f"Recommended action {brief.recommended_action!r} violates rule {rule_key!r}."
        )


def build_brief(
    subscriber_id: str,
    *,
    rag: Optional[PolicyRAG] = None,
    churn_model: Any = None,
    priority_df: Optional[pd.DataFrame] = None,
    segments_df: Optional[pd.DataFrame] = None,
    db_path: Path = DB_PATH,
    policies_dir: Path = POLICIES_DIR,
    max_retries: int = 2,
) -> dict[str, Any]:
    """Build and validate a retention brief for a single subscriber using SQLite, ML model, segments, and RAG."""
    if priority_df is None:
        priority_df = pd.read_csv(RETENTION_PRIORITY_PATH)
    if segments_df is None:
        segments_df = pd.read_csv(SEGMENTS_PATH)
    if churn_model is None:
        churn_model = joblib.load(CHURN_MODEL_PATH)
    if rag is None:
        rag = PolicyRAG(
            policies_dir=policies_dir,
            chunk_size=400,
            chunk_overlap=60,
            collection_name="tataplay_copilot_policies",
        )

    sql_tenure, sql_failed_6m, subs_df, rech_df = _load_subscriber_from_sqlite(
        subscriber_id, db_path=db_path
    )
    feature_row = compute_churn_feature_frame(subs_df, rech_df, include_target=False)
    computed_failed_6m = int(feature_row.iloc[0]["n_failed_6m"])
    computed_tenure = int(feature_row.iloc[0]["tenure_months"])
    if computed_failed_6m != sql_failed_6m or computed_tenure != sql_tenure:
        raise AssertionError(
            f"SQLite feature mismatch for {subscriber_id}: "
            f"SQL=({sql_tenure}, {sql_failed_6m}) vs shared=({computed_tenure}, {computed_failed_6m})"
        )

    rescored_prob = float(churn_model.predict_proba(feature_row[PRODUCTION_FEATURES])[:, 1][0])
    prio_match = priority_df.loc[priority_df["subscriber_id"] == subscriber_id]
    if not prio_match.empty:
        saved_prob = float(prio_match.iloc[0]["churn_probability"])
        if round(saved_prob, 4) != round(rescored_prob, 4):
            raise AssertionError(
                f"Re-scored probability ({rescored_prob:.6f}) disagrees with saved "
                f"retention_priority.csv probability ({saved_prob:.6f}) for {subscriber_id}."
            )
        churn_prob = saved_prob
    else:
        churn_prob = rescored_prob

    risk_band = derive_risk_band(churn_prob)
    seg_match = segments_df.loc[segments_df["subscriber_id"] == subscriber_id]
    if seg_match.empty:
        raise ValueError(f"Subscriber {subscriber_id!r} not found in {SEGMENTS_PATH}.")
    segment_name = str(seg_match.iloc[0]["segment_name"])

    query = (
        f"retention offer for a {risk_band} risk subscriber with "
        f"{sql_tenure} months tenure and {sql_failed_6m} failed recharges"
    )
    hits = rag.retrieve(query, k=3)
    context_blocks = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)

    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    system_msg = (
        "RETENTION BRIEF\n"
        "Reply with one JSON object only and use only the supplied policy context.\n"
        f"{parser.get_format_instructions()}"
    )
    user_msg = (
        "FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {int(sql_tenure)}\n"
        f"failed_recharges_6m: {int(sql_failed_6m)}\n"
        f"segment: {segment_name}\n\n"
        f"POLICY CONTEXT:\n{context_blocks}"
    )

    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]

    valid_policy_files = {p.name for p in policies_dir.glob("*.txt")}
    rule_key = expected_rule_key(risk_band, int(sql_tenure), int(sql_failed_6m))

    validated_brief: Optional[RetentionBrief] = None
    attempts_used = 0
    for attempt in range(max_retries + 1):
        attempts_used = attempt + 1
        raw_reply = str(call_llm(messages, temperature=0.0, max_tokens=300))
        try:
            candidate = parser.parse(raw_reply)
            _validate_brief_consistency(
                candidate,
                expected_subscriber_id=subscriber_id,
                expected_risk_band=risk_band,
                rule_key=rule_key,
                valid_policy_files=valid_policy_files,
            )
            validated_brief = candidate
            break
        except (OutputParserException, ValidationError, ValueError) as exc:
            messages.append({"role": "assistant", "content": raw_reply})
            messages.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

    if validated_brief is None:
        raise RuntimeError(f"Failed to generate a valid RetentionBrief for {subscriber_id} after retries.")

    return {
        "subscriber_id": subscriber_id,
        "facts": {
            "subscriber_id": subscriber_id,
            "risk_band": risk_band,
            "tenure_months": int(sql_tenure),
            "failed_recharges_6m": int(sql_failed_6m),
            "segment": segment_name,
            "churn_probability": round(churn_prob, 6),
            "rescored_churn_probability": round(rescored_prob, 6),
        },
        "risk_band": risk_band,
        "segment": segment_name,
        "rule_key": rule_key,
        "attempts": attempts_used,
        "retrieved_sources": [h["source"] for h in hits],
        "brief": json.loads(validated_brief.model_dump_json()),
    }


def run_retention_briefs(
    priority_path: Path = RETENTION_PRIORITY_PATH,
    segments_path: Path = SEGMENTS_PATH,
    model_path: Path = CHURN_MODEL_PATH,
    db_path: Path = DB_PATH,
    policies_dir: Path = POLICIES_DIR,
    output_path: Path = BRIEFS_OUTPUT_PATH,
) -> dict[str, Any]:
    """Generate, validate, and persist retention briefs for all 15 priority subscribers."""
    for req_path in (priority_path, segments_path, model_path, db_path):
        if not req_path.exists():
            raise FileNotFoundError(f"Required input artifact not found: {req_path}")

    priority_df = pd.read_csv(priority_path)
    segments_df = pd.read_csv(segments_path)
    churn_model = joblib.load(model_path)
    rag = PolicyRAG(
        policies_dir=policies_dir,
        chunk_size=400,
        chunk_overlap=60,
        collection_name="tataplay_copilot_policies",
    )

    mock_llm.reset()
    reset_client_stats()

    records: list[dict[str, Any]] = []
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for _, row in priority_df.iterrows():
            sid = str(row["subscriber_id"])
            item = build_brief(
                sid,
                rag=rag,
                churn_model=churn_model,
                priority_df=priority_df,
                segments_df=segments_df,
                db_path=db_path,
                policies_dir=policies_dir,
            )
            records.append(item)
            fh.write(json.dumps(item) + "\n")

    stats = get_client_stats()
    risk_band_counts: dict[str, int] = {}
    action_counts: dict[str, int] = {}
    rule_counts: dict[str, int] = {}
    for rec in records:
        rb = rec["risk_band"]
        act = rec["brief"]["recommended_action"]
        rk = rec["rule_key"]
        risk_band_counts[rb] = risk_band_counts.get(rb, 0) + 1
        action_counts[act] = action_counts.get(act, 0) + 1
        rule_counts[rk] = rule_counts.get(rk, 0) + 1

    return {
        "total_priority_subscribers": int(len(priority_df)),
        "valid_briefs_count": len(records),
        "risk_band_counts": risk_band_counts,
        "recommended_action_counts": action_counts,
        "rule_counts": rule_counts,
        "recovered_rate_limits": stats["recovered_rate_limits"],
        "total_api_calls": stats["total_calls"],
        "output_path": str(output_path),
        "briefs": records,
    }


if __name__ == "__main__":
    summary = run_retention_briefs()
    print("Retention briefs generated:")
    print("  valid_briefs_count:", summary["valid_briefs_count"])
    print("  risk_band_counts:", summary["risk_band_counts"])
    print("  recommended_action_counts:", summary["recommended_action_counts"])
