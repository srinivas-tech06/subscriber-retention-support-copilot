"""Task 4: Chunking, ChromaDB cosine RAG, retrieval evaluation, calibration, and chunk-size ablation."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import chromadb
from chromadb.utils import embedding_functions
import pandas as pd

from llm_client import call_llm, reset_client_stats
import mock_llm


POLICIES_DIR = Path("data/policies")
POLICY_EVAL_PATH = Path("data/raw/policy_eval.csv")
RAG_EVAL_OUTPUT_PATH = Path("outputs/rag_eval.csv")

FALLBACK_ANSWER = "I don't have enough information to answer that."
EMBEDDING_BACKEND = "ONNXMiniLM_L6_V2"


def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    """Split text into overlapping chunks starting every (size - overlap) chars while start + overlap < len(text)."""
    if size <= overlap:
        raise ValueError(f"Chunk size ({size}) must exceed overlap ({overlap}).")
    cleaned = text.strip()
    if not cleaned:
        return []
    chunks: list[str] = []
    start = 0
    step = size - overlap
    while start + overlap < len(cleaned):
        chunks.append(cleaned[start : start + size])
        start += step
    if not chunks:
        chunks.append(cleaned[:size])
    return chunks


class PolicyRAG:
    """In-memory ChromaDB cosine RAG over Tata Play policy documents."""

    def __init__(
        self,
        policies_dir: Path = POLICIES_DIR,
        chunk_size: int = 400,
        chunk_overlap: int = 60,
        collection_name: str = "tataplay_policies",
        rejection_threshold: float = 0.32,
    ) -> None:
        """Build an in-memory cosine ChromaDB collection from policy files."""
        self.policies_dir = policies_dir
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.rejection_threshold = rejection_threshold

        self._client = chromadb.Client()
        try:
            self._client.delete_collection(name=collection_name)
        except Exception:
            pass
        self._ef = embedding_functions.ONNXMiniLM_L6_V2()
        self.collection = self._client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=self._ef,
        )

        self.policy_texts: dict[str, str] = {}
        self.chunk_counts_by_file: dict[str, int] = {}
        ids: list[str] = []
        docs: list[str] = []
        metas: list[dict[str, Any]] = []

        for path in sorted(policies_dir.glob("*.txt")):
            raw_text = path.read_text(encoding="utf-8")
            self.policy_texts[path.name] = raw_text
            file_chunks = chunk_text(raw_text, size=chunk_size, overlap=chunk_overlap)
            self.chunk_counts_by_file[path.name] = len(file_chunks)
            for idx, chunk in enumerate(file_chunks):
                ids.append(f"{path.name}::chunk_{idx}")
                docs.append(chunk)
                metas.append({"source": path.name, "chunk": idx})

        if ids:
            self.collection.add(ids=ids, documents=docs, metadatas=metas)
        self.total_chunks = len(ids)

    def retrieve(self, query: str, k: int = 3) -> list[dict[str, Any]]:
        """Retrieve top-k chunks with source filename, cosine similarity (1 - distance), and text."""
        res = self.collection.query(query_texts=[query], n_results=k)
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]
        hits: list[dict[str, Any]] = []
        for doc, meta, dist in zip(docs, metas, dists):
            hits.append(
                {
                    "source": str(meta["source"]),
                    "chunk": int(meta["chunk"]),
                    "similarity": round(float(1.0 - dist), 4),
                    "text": str(doc),
                }
            )
        return hits

    def answer(self, question: str, k: int = 3) -> tuple[str, list[str]]:
        """Answer question using only retrieved context when top-1 similarity meets threshold."""
        hits = self.retrieve(question, k=k)
        if not hits or hits[0]["similarity"] < self.rejection_threshold:
            return FALLBACK_ANSWER, []

        context_blocks = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
        system_msg = (
            "POLICY ASSISTANT\n"
            "Answer the question using only the context below. "
            "If the context does not contain enough information, respond with: "
            f"\"{FALLBACK_ANSWER}\""
        )
        user_msg = f"CONTEXT:\n{context_blocks}\n\nQUESTION:\n{question}"
        reply = str(
            call_llm(
                [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.0,
                max_tokens=300,
            )
        )
        sources = [h["source"] for h in hits]
        return reply, sources

    def answer_ungrounded(self, question: str) -> str:
        """Call POLICY ASSISTANT without grounding instructions or retrieval threshold."""
        return str(
            call_llm(
                [
                    {"role": "system", "content": "POLICY ASSISTANT. Answer the question."},
                    {"role": "user", "content": question},
                ],
                temperature=0.0,
                max_tokens=300,
            )
        )


def _keyword_baseline_predict(question: str, policy_texts: dict[str, str]) -> str:
    """Pick the policy file sharing the most non-STOP words with question (ties alphabetically)."""
    q_words = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
    best_file = sorted(policy_texts.keys())[0]
    best_overlap = -1
    for fname in sorted(policy_texts.keys()):
        doc_words = set(re.findall(r"[a-z]+", policy_texts[fname].lower())) - mock_llm.STOP
        overlap = len(q_words & doc_words)
        if overlap > best_overlap:
            best_overlap = overlap
            best_file = fname
    return best_file


def _fact_present(expected_fact: str, text: str) -> bool:
    """Check whether expected_fact appears in text (normalizing whitespace from chunk splits)."""
    norm_text = re.sub(r"\s+", " ", text).lower()
    norm_fact = re.sub(r"\s+", " ", expected_fact).lower().strip()
    return norm_fact in norm_text


def evaluate_policy_rag(
    policies_dir: Path = POLICIES_DIR,
    eval_path: Path = POLICY_EVAL_PATH,
    output_path: Path = RAG_EVAL_OUTPUT_PATH,
) -> dict[str, Any]:
    """Run Task 4(a)-(e): chunking, cosine retrieval, calibration, grounded/ungrounded QA, and 200/30 ablation."""
    if not eval_path.exists():
        raise FileNotFoundError(f"Policy eval dataset not found: {eval_path}")

    eval_df = pd.read_csv(eval_path).fillna("")
    rag_400 = PolicyRAG(
        policies_dir=policies_dir,
        chunk_size=400,
        chunk_overlap=60,
        collection_name="tataplay_policies_400_60",
    )

    # First pass: evaluate retrieval and calibrate threshold
    retrieval_rows: list[dict[str, Any]] = []
    answerable_sims: list[float] = []
    unanswerable_sims: list[float] = []
    top3_hits = 0
    top1_hits = 0
    keyword_top1_hits = 0

    for _, row in eval_df.iterrows():
        question = str(row["question"])
        expected_file = str(row["expected_file"]).strip()
        expected_fact = str(row["expected_fact"]).strip()
        hits = rag_400.retrieve(question, k=3)
        top1_src = hits[0]["source"]
        top1_sim = hits[0]["similarity"]
        hit_at_3 = bool(expected_file and any(h["source"] == expected_file for h in hits))
        kw_pred = _keyword_baseline_predict(question, rag_400.policy_texts)

        if expected_file:
            answerable_sims.append(top1_sim)
            if hit_at_3:
                top3_hits += 1
            if top1_src == expected_file:
                top1_hits += 1
            if kw_pred == expected_file:
                keyword_top1_hits += 1
        else:
            unanswerable_sims.append(top1_sim)

        retrieval_rows.append(
            {
                "question": question,
                "expected_file": expected_file,
                "expected_fact": expected_fact,
                "top1_source": top1_src,
                "top1_similarity": top1_sim,
                "hit_at_3": hit_at_3,
                "keyword_pred": kw_pred,
                "hits": hits,
            }
        )

    calibrated_threshold = round((min(answerable_sims) + max(unanswerable_sims)) / 2.0, 4)
    margin = round(min(answerable_sims) - max(unanswerable_sims), 4)
    rag_400.rejection_threshold = calibrated_threshold

    # Second pass: grounded answers (reset mock_llm)
    mock_llm.reset()
    reset_client_stats()
    grounded_answers: list[str] = []
    for item in retrieval_rows:
        ans, _ = rag_400.answer(item["question"], k=3)
        grounded_answers.append(ans)

    # Third pass: ungrounded answers (reset mock_llm)
    mock_llm.reset()
    reset_client_stats()
    ungrounded_answers: list[str] = []
    for item in retrieval_rows:
        ungrounded_answers.append(rag_400.answer_ungrounded(item["question"]))

    grounded_fact_hits = 0
    unanswerable_fallback_hits = 0
    rag_eval_records: list[dict[str, Any]] = []
    for item, g_ans, u_ans in zip(retrieval_rows, grounded_answers, ungrounded_answers):
        if item["expected_file"]:
            if _fact_present(item["expected_fact"], g_ans):
                grounded_fact_hits += 1
        else:
            if g_ans.strip() == FALLBACK_ANSWER:
                unanswerable_fallback_hits += 1
        rag_eval_records.append(
            {
                "question": item["question"],
                "expected_file": item["expected_file"],
                "top1_source": item["top1_source"],
                "top1_similarity": item["top1_similarity"],
                "hit_at_3": item["hit_at_3"],
                "grounded_answer": g_ans,
                "ungrounded_answer": u_ans,
            }
        )

    out_df = pd.DataFrame(rag_eval_records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)

    # Task 4(e): Chunk size ablation (200 / 30)
    rag_200 = PolicyRAG(
        policies_dir=policies_dir,
        chunk_size=200,
        chunk_overlap=30,
        collection_name="tataplay_policies_200_30",
        rejection_threshold=0.0,  # Evaluate retrieval + grounded QA directly on the 12 answerable questions
    )
    mock_llm.reset()
    reset_client_stats()
    ablation_top3_fact_hits = 0
    ablation_grounded_fact_hits = 0
    for item in retrieval_rows:
        if not item["expected_file"]:
            continue
        hits_200 = rag_200.retrieve(item["question"], k=3)
        combined_top3 = " ".join(h["text"] for h in hits_200)
        if _fact_present(item["expected_fact"], combined_top3):
            ablation_top3_fact_hits += 1
        ans_200, _ = rag_200.answer(item["question"], k=3)
        if _fact_present(item["expected_fact"], ans_200):
            ablation_grounded_fact_hits += 1

    return {
        "embedding_backend": EMBEDDING_BACKEND,
        "chunk_400_60": {
            "total_chunks": rag_400.total_chunks,
            "chunk_counts_by_file": rag_400.chunk_counts_by_file,
            "answerable_count": len(answerable_sims),
            "top3_file_hits": top3_hits,
            "top1_file_hits": top1_hits,
            "answerable_sim_min": round(min(answerable_sims), 4),
            "answerable_sim_max": round(max(answerable_sims), 4),
            "answerable_sim_mean": round(sum(answerable_sims) / len(answerable_sims), 4),
            "unanswerable_sims": [
                {"question": r["question"], "top1_similarity": r["top1_similarity"], "top1_source": r["top1_source"]}
                for r in retrieval_rows
                if not r["expected_file"]
            ],
            "keyword_baseline_top1_hits": keyword_top1_hits,
            "calibrated_threshold": calibrated_threshold,
            "threshold_margin": margin,
            "grounded_fact_hits": grounded_fact_hits,
            "unanswerable_fallback_hits": unanswerable_fallback_hits,
            "ungrounded_unique_answers": sorted(set(ungrounded_answers)),
        },
        "chunk_200_30_ablation": {
            "total_chunks": rag_200.total_chunks,
            "chunk_counts_by_file": rag_200.chunk_counts_by_file,
            "top3_fact_hits": ablation_top3_fact_hits,
            "grounded_fact_hits": ablation_grounded_fact_hits,
        },
        "output_path": str(output_path),
    }
