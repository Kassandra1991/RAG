"""Evaluate the current hybrid retrieve-20, rerank, top-5, cite pipeline on QASPER dev."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
from sentence_transformers import CrossEncoder, SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

from evaluation.generation_metrics import (
    aggregate_generation_scores,
    answer_correctness,
    citation_scores,
    gold_answers,
    judge_answer,
)
from evaluation.retrieval_metrics import (
    aggregate_ranking_scores,
    index_chunks_by_paper,
    load_dev_questions,
    relevant_chunk_ids,
    score_ranking,
    visible_chunks,
)
from src.generation import generate_answer, generation_model
from src.query_rewrite import rewrite_query
from src.reranking import RERANKER_NAME, rerank
from src.retrieval import (
    ACCESS_LEVELS,
    CANDIDATE_K,
    MODEL_NAME,
    TOP_K,
    embedding_store_config,
    retrieve,
)

OUTPUT_PATH = ROOT / "artifacts" / "eval_dev_public_hybrid.json"
GENERATION_SAMPLE_SIZE = 20
SAMPLE_SEED = 42


def connect():
    return psycopg.connect(
        host=os.environ["POSTGRES_HOST"],
        port=os.environ["POSTGRES_PORT"],
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        connect_timeout=5,
    )


def load_active_chunks():
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    c.chunk_id,
                    c.document_id,
                    c.paper_id,
                    c.text,
                    dv.access_level
                FROM chunks AS c
                INNER JOIN document_versions AS dv
                    ON dv.paper_id = c.paper_id
                   AND dv.version = c.version
                WHERE dv.status = 'active'
                """
            )
            rows = cur.fetchall()
    chunks = []
    for chunk_id, document_id, paper_id, text, access_level in rows:
        chunks.append(
            {
                "chunk_id": chunk_id,
                "document_id": document_id,
                "paper_id": paper_id,
                "text": text,
                "access_level": access_level,
            }
        )
    return chunks


def pick_generation_sample(questions, relevant_by_id, sample_size, seed):
    eligible = [
        question
        for question in questions
        if relevant_by_id.get(question["question_id"])
    ]
    eligible.sort(key=lambda item: item["question_id"])
    if sample_size >= len(eligible):
        sample = list(eligible)
    else:
        rng = random.Random(seed)
        sample = rng.sample(eligible, sample_size)
    sample.sort(key=lambda item: item["question_id"])
    return sample


def ranking_fields(prefix, scores):
    return {f"{prefix}_{key}": value for key, value in scores.items()}


def compact_hits(hits):
    return [
        {
            "chunk_id": hit["chunk_id"],
            "paper_id": hit["paper_id"],
            "text": hit["text"],
        }
        for hit in hits
    ]


def evaluate_retrieval(
    questions,
    chunks,
    access,
    embedder,
    reranker,
    keep_hits_for=None,
    store="base",
    rewrite=False,
    restrict_paper=False,
):
    visible = visible_chunks(chunks, access)
    by_paper = index_chunks_by_paper(visible)
    keep_hits_for = set(keep_hits_for or [])
    rows = []
    relevant_by_id = {}

    for question in questions:
        relevant_by_id[question["question_id"]] = relevant_chunk_ids(question, by_paper)

    for index, question in enumerate(questions, start=1):
        relevant = relevant_by_id[question["question_id"]]
        search_query = (
            rewrite_query(question["question"]) if rewrite else question["question"]
        )
        candidates = retrieve(
            question["question"],
            access,
            top_k=CANDIDATE_K,
            model=embedder,
            store=store,
            rewrite=rewrite,
            paper_id=question["paper_id"] if restrict_paper else None,
        )
        retrieved_ids = [hit["chunk_id"] for hit in candidates]
        reranked = rerank(
            question["question"],
            candidates,
            top_k=CANDIDATE_K,
            model=reranker,
        )
        reranked_ids = [hit["chunk_id"] for hit in reranked]
        before = score_ranking(retrieved_ids, relevant, k=TOP_K, candidate_k=CANDIDATE_K)
        after = score_ranking(reranked_ids, relevant, k=TOP_K, candidate_k=CANDIDATE_K)
        row = {
            "question_id": question["question_id"],
            "paper_id": question["paper_id"],
            "question": question["question"],
            "search_query": search_query,
            "relevant_chunk_ids": relevant,
            "retrieved_ids": retrieved_ids,
            "reranked_ids": reranked_ids,
            "returned_ids": reranked_ids[:TOP_K],
        }
        if question["question_id"] in keep_hits_for:
            row["returned_hits"] = compact_hits(reranked[:TOP_K])
        row.update(ranking_fields("before", before))
        row.update(ranking_fields("after", after))
        rows.append(row)
        if index % 25 == 0 or index == len(questions):
            print(f"retrieval {index}/{len(questions)}", flush=True)

    return rows, relevant_by_id


def evaluate_generation(sample, retrieval_by_id, client, model_name):
    rows = []
    failures = []
    for index, question in enumerate(sample, start=1):
        retrieval_row = retrieval_by_id[question["question_id"]]
        hits = retrieval_row.get("returned_hits") or []
        try:
            result = generate_answer(
                question["question"],
                hits,
                model=model_name,
                client=client,
            )
            cited = result["cited_chunk_ids"]
            correctness = answer_correctness(result["answer"], question)
            citations = citation_scores(
                cited,
                retrieval_row["relevant_chunk_ids"],
                retrieval_row["returned_ids"],
            )
            judged = judge_answer(
                question["question"],
                hits,
                result["answer"],
                gold_answers(question),
                model_name,
                client,
            )
            row = {
                "question_id": question["question_id"],
                "paper_id": question["paper_id"],
                "question": question["question"],
                "gold_answers": gold_answers(question),
                "answer": result["answer"],
                "supported": result["supported"],
                "cited_chunk_ids": cited,
                "returned_ids": retrieval_row["returned_ids"],
                "relevant_chunk_ids": retrieval_row["relevant_chunk_ids"],
                "answer_correctness": correctness,
            }
            row.update(citations)
            row.update(judged)
            rows.append(row)
        except (OpenAIError, json.JSONDecodeError, ValueError, KeyError, IndexError) as exc:
            detail = str(exc).splitlines()[0].strip()
            if len(detail) > 240:
                detail = detail[:240]
            failures.append(
                {
                    "question_id": question["question_id"],
                    "error": detail,
                }
            )
        print(f"generation {index}/{len(sample)}", flush=True)
    return rows, failures


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval and generated answers on QASPER dev"
    )
    parser.add_argument("--access", default="public", help="Caller access: public or internal")
    parser.add_argument(
        "--generation-sample",
        type=int,
        default=GENERATION_SAMPLE_SIZE,
        help="Number of questions for generation metrics",
    )
    parser.add_argument("--seed", type=int, default=SAMPLE_SEED)
    parser.add_argument("--limit", type=int, default=0, help="Optional retrieval question cap")
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument(
        "--embedding-store",
        default="base",
        choices=("base", "large"),
        help="Vector store: base keeps bge-base, large uses bge-large",
    )
    parser.add_argument(
        "--restrict-paper",
        action="store_true",
        help="Search only chunks of the question's paper",
    )
    parser.add_argument(
        "--query-rewrite",
        action="store_true",
        help="Rewrite the question before search",
    )
    parser.add_argument(
        "--no-query-rewrite",
        action="store_true",
        help="Search with the original question",
    )
    parser.add_argument("--output", default=str(OUTPUT_PATH))
    return parser.parse_args(argv)


def print_summary(payload):
    retrieval = payload["retrieval"]
    before = retrieval["before_rerank"]
    after = retrieval["after_rerank"]
    print("Eval summary")
    print(f"access: {payload['access']}")
    print(f"retrieval questions: {retrieval['question_count']}")
    candidate_k = payload["pipeline"]["retrieve"]
    print(
        "before rerank: "
        f"Recall@5={before['recall_at_5']:.4f} "
        f"Precision@5={before['precision_at_5']:.4f} "
        f"MRR@5={before['mrr_at_5']:.4f} "
        f"Recall@{candidate_k}={before[f'recall_at_{candidate_k}']:.4f} "
        f"MRR@{candidate_k}={before[f'mrr_at_{candidate_k}']:.4f}"
    )
    print(
        "after rerank: "
        f"Recall@5={after['recall_at_5']:.4f} "
        f"Precision@5={after['precision_at_5']:.4f} "
        f"MRR@5={after['mrr_at_5']:.4f} "
        f"Recall@{candidate_k}={after[f'recall_at_{candidate_k}']:.4f} "
        f"MRR@{candidate_k}={after[f'mrr_at_{candidate_k}']:.4f}"
    )
    generation = payload.get("generation")
    if generation:
        metrics = generation["metrics"]
        print(f"generation questions: {generation['question_count']}")
        print(
            "generation: "
            f"correctness_f1={metrics['answer_correctness_f1']:.4f} "
            f"correctness_judge={metrics['answer_correctness_judge']:.4f} "
            f"faithfulness={metrics['faithfulness']:.4f} "
            f"citation_accuracy={metrics['citation_accuracy']:.4f}"
        )
        print("generation sample:")
        for item in generation["questions"]:
            print(f"  {item['question_id']}  {item['question']}")
    if payload.get("failures"):
        print(f"failures: {len(payload['failures'])}")


def strip_saved_hits(payload):
    for row in payload["retrieval"]["rows"]:
        row.pop("returned_hits", None)
    return payload


def main(argv=None):
    args = parse_args(argv)
    if args.access not in ACCESS_LEVELS:
        print("error: --access must be public or internal", file=sys.stderr)
        return 2

    questions = load_dev_questions()
    if args.limit and args.limit > 0:
        questions = questions[: args.limit]

    store_config = embedding_store_config(args.embedding_store)
    embedding_model_name = store_config["model_name"]
    rewrite = bool(args.query_rewrite) and not args.no_query_rewrite
    if rewrite:
        print(f"Rewriting questions with {generation_model()}", flush=True)
    else:
        print("Query rewrite off", flush=True)
    if args.restrict_paper:
        print("Search restricted to the question paper", flush=True)
    print(f"Loading embedding model {embedding_model_name}", flush=True)
    embedder = SentenceTransformer(embedding_model_name)
    print(f"Loading reranker {RERANKER_NAME}", flush=True)
    reranker = CrossEncoder(RERANKER_NAME)

    chunks = load_active_chunks()
    visible = visible_chunks(chunks, args.access)
    by_paper = index_chunks_by_paper(visible)
    relevant_preview = {
        question["question_id"]: relevant_chunk_ids(question, by_paper)
        for question in questions
    }
    sample = []
    if not args.skip_generation:
        sample = pick_generation_sample(
            questions,
            relevant_preview,
            args.generation_sample,
            args.seed,
        )

    started = time.perf_counter()
    retrieval_rows, relevant_by_id = evaluate_retrieval(
        questions,
        chunks,
        args.access,
        embedder,
        reranker,
        keep_hits_for=[question["question_id"] for question in sample],
        store=args.embedding_store,
        rewrite=rewrite,
        restrict_paper=args.restrict_paper,
    )
    retrieval_seconds = time.perf_counter() - started

    retrieval_by_id = {row["question_id"]: row for row in retrieval_rows}
    generation_rows = []
    failures = []
    generation_seconds = 0.0
    model_name = None
    if not args.skip_generation:
        model_name = generation_model()
        client = OpenAI()
        gen_started = time.perf_counter()
        generation_rows, failures = evaluate_generation(
            sample,
            retrieval_by_id,
            client,
            model_name,
        )
        generation_seconds = time.perf_counter() - gen_started

    payload = {
        "split": "dev",
        "access": args.access,
        "pipeline": {
            "retrieve": CANDIDATE_K,
            "reranker": RERANKER_NAME,
            "return_k": TOP_K,
            "embedding_model": embedding_model_name,
            "embedding_store": args.embedding_store,
            "query_rewrite_model": generation_model() if rewrite else None,
            "search_query": "rewritten" if rewrite else "original",
            "search_scope": "question_paper" if args.restrict_paper else "corpus",
            "rerank_query": "original",
            "answer_query": "original",
            "generation_model": model_name,
        },
        "gold": (
            "QASPER dev questions with at least one answerable annotation that lists evidence"
        ),
        "relevance": (
            "A visible active chunk is relevant when its cleaned text matches a gold "
            "evidence string from the same paper."
        ),
        "retrieval": {
            "question_count": len(retrieval_rows),
            "questions_with_visible_relevant_chunks": sum(
                1 for row in retrieval_rows if row["relevant_chunk_ids"]
            ),
            "before_rerank": aggregate_ranking_scores(
                retrieval_rows, "before", candidate_k=CANDIDATE_K
            ),
            "after_rerank": aggregate_ranking_scores(
                retrieval_rows, "after", candidate_k=CANDIDATE_K
            ),
            "seconds": retrieval_seconds,
            "rows": retrieval_rows,
        },
        "generation": None,
        "failures": failures,
        "seconds": {
            "retrieval": retrieval_seconds,
            "generation": generation_seconds,
        },
    }
    if not args.skip_generation:
        payload["generation"] = {
            "question_count": len(generation_rows),
            "sample_size_requested": args.generation_sample,
            "seed": args.seed,
            "sample_rule": (
                "Fixed sample of questions that have gold evidence and at least one "
                "visible relevant chunk. Eligible question ids are sorted, then "
                f"random.Random({args.seed}).sample selects {args.generation_sample}."
            ),
            "questions": [
                {
                    "question_id": question["question_id"],
                    "paper_id": question["paper_id"],
                    "question": question["question"],
                }
                for question in sample
            ],
            "metrics": aggregate_generation_scores(generation_rows) if generation_rows else {},
            "seconds": generation_seconds,
            "rows": generation_rows,
        }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serializable = json.loads(json.dumps(strip_saved_hits(payload), default=str))
    output_path.write_text(
        json.dumps(serializable, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print_summary(payload)
    print(f"wrote {output_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
