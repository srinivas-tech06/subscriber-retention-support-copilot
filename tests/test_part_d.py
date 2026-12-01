"""Automated test suite for Part D — Support Copilot: Prompts, Validation, Retrieval, Retention Briefs."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import joblib
import pandas as pd
from pydantic import ValidationError

import llm_client
import mock_llm
from src.churn.feature_engineering import PRODUCTION_FEATURES, compute_churn_feature_frame
from src.support.copilot import (
    BRIEFS_OUTPUT_PATH,
    CHURN_MODEL_PATH,
    RETENTION_PRIORITY_PATH,
    RetentionBrief,
    _action_matches_rule,
    _load_subscriber_from_sqlite,
    derive_risk_band,
    expected_rule_key,
)
from src.support.pipeline import PART_D_RESULTS_PATH
from src.support.policy_rag import FALLBACK_ANSWER, POLICIES_DIR, RAG_EVAL_OUTPUT_PATH, chunk_text
from src.support.ticket_classifier import CLASSIFICATION_OUTPUT_PATH, VALID_LABELS
from src.support.ticket_extractor import EXTRACTIONS_OUTPUT_PATH, TicketRecord


GENERATE_DATA_SHA256 = "488EF67F81BC6129DF8AFD788EA3FFCFBBF47C9A584BDAE4C7505617E521D7AA"
MOCK_LLM_SHA256 = "479540E09BA63011A2E603B32583AACB0339210C264BE0295A0B296B809D3FFB"


class TestPartDSupportCopilot(unittest.TestCase):
    """Validate Part D LLM client, classification, extraction, RAG, and retention copilot."""

    @classmethod
    def setUpClass(cls) -> None:
        if not PART_D_RESULTS_PATH.exists():
            raise unittest.SkipTest("Run python -m src.support.pipeline before executing Part D tests.")
        cls.results = json.loads(PART_D_RESULTS_PATH.read_text(encoding="utf-8"))

    def test_immutable_source_hashes(self) -> None:
        gen_hash = hashlib.sha256(Path("generate_data.py").read_bytes()).hexdigest().upper()
        mock_hash = hashlib.sha256(Path("mock_llm.py").read_bytes()).hexdigest().upper()
        self.assertEqual(gen_hash, GENERATE_DATA_SHA256)
        self.assertEqual(mock_hash, MOCK_LLM_SHA256)

    def test_llm_client_status_retry_and_live_switch(self) -> None:
        t1 = self.results["task1_llm_client"]
        self.assertEqual(t1["demo_a_401_status"], 401)
        self.assertEqual(t1["demo_a_404_status"], 404)
        self.assertEqual(t1["demo_b_max_tokens_3"]["finish_reason"], "length")
        self.assertEqual(t1["demo_c_stateless_vs_history"]["without_history"], "I do not know your name.")
        self.assertEqual(t1["demo_c_stateless_vs_history"]["with_history"], "Your name is Asha.")
        self.assertEqual(t1["demo_d_30_calls_retry"]["successful_responses"], 30)
        self.assertEqual(t1["demo_d_30_calls_retry"]["recovered_rate_limits"], 3)
        self.assertEqual(t1["demo_d_30_calls_retry"]["total_post_calls"], 33)

        # Verify 400 error raises without retrying
        mock_llm.reset()
        llm_client.reset_client_stats()
        with self.assertRaises(llm_client.LLMClientError) as ctx:
            llm_client.call_llm([])
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(llm_client.get_client_stats()["total_calls"], 1)

        # Verify LLM_MODE=live routes to requests.post without embedding a key
        fake_resp = mock_llm.Response(
            200,
            {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {}},
        )
        with patch.dict(os.environ, {"LLM_MODE": "live", "OPENROUTER_API_KEY": "test-env-key"}):
            with patch("llm_client.requests.post", return_value=fake_resp) as mock_post:
                out = llm_client.call_llm([{"role": "user", "content": "ping"}])
        self.assertEqual(out, "ok")
        mock_post.assert_called_once()

    def test_ticket_classification_counts_and_csv(self) -> None:
        t2 = self.results["task2_classification"]
        self.assertEqual(t2["readable_tickets"], 146)
        modes = t2["metrics_by_mode"]
        self.assertEqual(modes["weak"]["valid_label_count"], 0)
        self.assertEqual(modes["weak"]["recovered_rate_limits"], 18)
        self.assertEqual(modes["zero_shot"]["valid_label_count"], 146)
        self.assertEqual(modes["zero_shot"]["correct_count"], 123)
        self.assertEqual(modes["zero_shot"]["recovered_rate_limits"], 18)
        self.assertEqual(modes["few_shot"]["valid_label_count"], 146)
        self.assertEqual(modes["few_shot"]["correct_count"], 142)
        self.assertEqual(modes["few_shot"]["recovered_rate_limits"], 18)

        clf_df = pd.read_csv(CLASSIFICATION_OUTPUT_PATH)
        self.assertEqual(len(clf_df), 146)
        self.assertEqual(list(clf_df.columns), ["ticket_id", "true_category", "zero_shot", "few_shot"])
        self.assertTrue(clf_df["zero_shot"].isin(VALID_LABELS).all())
        self.assertTrue(clf_df["few_shot"].isin(VALID_LABELS).all())

    def test_ticket_extraction_and_pydantic_validation(self) -> None:
        # Direct Pydantic checks
        coerced = TicketRecord(subscriber_id=None, category="billing", urgency="3", wants_refund=False)  # type: ignore[arg-type]
        self.assertIs(type(coerced.urgency), int)
        self.assertEqual(coerced.urgency, 3)
        with self.assertRaises(ValidationError):
            TicketRecord(subscriber_id=None, category="billing", urgency=9, wants_refund=False)
        with self.assertRaises(ValidationError):
            TicketRecord(subscriber_id=None, category="refund", urgency=2, wants_refund=True)  # type: ignore[arg-type]

        t3 = self.results["task3_extraction"]
        self.assertEqual(t3["outcome_counts"]["valid_first_attempt"], 118)
        self.assertEqual(t3["outcome_counts"]["valid_after_retry"], 28)
        self.assertEqual(t3["outcome_counts"]["manual_review"], 4)
        self.assertEqual(t3["first_attempt_failures_total"], 32)
        self.assertEqual(t3["recovered_rate_limits"], 23)
        self.assertEqual(t3["wants_refund_true_count"], 31)
        self.assertEqual(t3["null_subscriber_id_count"], 75)

        lines = EXTRACTIONS_OUTPUT_PATH.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 150)
        parsed = [json.loads(line) for line in lines]
        self.assertEqual(sum(1 for row in parsed if row["status"] == "manual_review"), 4)
        self.assertEqual(sum(1 for row in parsed if row["status"] == "valid"), 146)

    def test_policy_rag_retrieval_threshold_and_ablation(self) -> None:
        # Chunking check
        counts = {p.name: len(chunk_text(p.read_text(encoding="utf-8"), size=400, overlap=60)) for p in sorted(POLICIES_DIR.glob("*.txt"))}
        self.assertEqual(sum(counts.values()), 13)

        t4 = self.results["task4_policy_rag"]
        c400 = t4["chunk_400_60"]
        self.assertEqual(c400["total_chunks"], 13)
        self.assertEqual(c400["top3_file_hits"], 12)
        self.assertEqual(c400["top1_file_hits"], 12)
        self.assertEqual(c400["keyword_baseline_top1_hits"], 9)
        self.assertEqual(c400["grounded_fact_hits"], 12)
        self.assertEqual(c400["unanswerable_fallback_hits"], 4)
        self.assertGreater(c400["calibrated_threshold"], max(u["top1_similarity"] for u in c400["unanswerable_sims"]))
        self.assertLess(c400["calibrated_threshold"], c400["answerable_sim_min"])

        c200 = t4["chunk_200_30_ablation"]
        self.assertEqual(c200["total_chunks"], 25)
        self.assertEqual(c200["top3_fact_hits"], 11)
        self.assertEqual(c200["grounded_fact_hits"], 8)

        rag_df = pd.read_csv(RAG_EVAL_OUTPUT_PATH).fillna("")
        self.assertEqual(len(rag_df), 16)
        self.assertEqual(
            list(rag_df.columns),
            ["question", "expected_file", "top1_source", "top1_similarity", "hit_at_3", "grounded_answer", "ungrounded_answer"],
        )
        unans_rows = rag_df.loc[rag_df["expected_file"] == ""]
        self.assertTrue((unans_rows["grounded_answer"] == FALLBACK_ANSWER).all())

    def test_retention_briefs_consistency_and_rescoring(self) -> None:
        lines = BRIEFS_OUTPUT_PATH.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 15)

        prio_df = pd.read_csv(RETENTION_PRIORITY_PATH)
        model = joblib.load(CHURN_MODEL_PATH)

        for line in lines:
            entry = json.loads(line)
            sid = entry["subscriber_id"]
            brief = RetentionBrief.model_validate(entry["brief"])
            facts = entry["facts"]

            self.assertEqual(brief.subscriber_id, sid)
            self.assertEqual(brief.risk_band, entry["risk_band"])
            self.assertEqual(brief.policy_source, "retention_offers_policy.txt")

            # Re-score independently from SQLite + shared feature builder
            sql_tenure, sql_failed, subs_df, rech_df = _load_subscriber_from_sqlite(sid)
            feat_row = compute_churn_feature_frame(subs_df, rech_df, include_target=False)
            rescored_prob = float(model.predict_proba(feat_row[PRODUCTION_FEATURES])[:, 1][0])
            saved_prob = float(prio_df.loc[prio_df["subscriber_id"] == sid, "churn_probability"].iloc[0])
            self.assertAlmostEqual(rescored_prob, saved_prob, places=4)

            expected_band = derive_risk_band(saved_prob)
            self.assertEqual(brief.risk_band, expected_band)
            rk = expected_rule_key(expected_band, sql_tenure, sql_failed)
            self.assertTrue(_action_matches_rule(rk, brief.recommended_action))
            self.assertEqual(facts["tenure_months"], sql_tenure)
            self.assertEqual(facts["failed_recharges_6m"], sql_failed)


if __name__ == "__main__":
    unittest.main()
