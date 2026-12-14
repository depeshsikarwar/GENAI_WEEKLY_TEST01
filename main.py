"""CLI runner and assessment evaluator for Classical Philosophy & Statecraft Text Explorer."""

from __future__ import annotations

import argparse
import json

from config import get_settings
from ingest import ensure_vector_store
from rag import answer

ASSESSMENT_QUESTIONS: list[tuple[str, str]] = [
    (
        "Q1",
        "According to the Saptanga theory section of the provided text, "
        "what are the seven constituent limbs (Prakritis) of a sovereign state?",
    ),
    (
        "Q2",
        "In which year was the Battle of Plassey fought between the British East India Company "
        "and the Nawab of Bengal?",
    ),
    (
        "Q3",
        "How many categories of envoys (Dutas) are identified in the text according to their "
        "level of authority, and what are their designations?",
    ),
    (
        "Q4",
        "What metaphor does Chapter 2 of the provided text use to explain how a person of "
        "steady wisdom (Sthitaprajna) withdraws their senses from sense objects?",
    ),
    (
        "Q5",
        "Which political coalition won the 2024 Indian General Election?",
    ),
]


def run_assessment(rebuild: bool = False, as_json: bool = False) -> list[dict]:
    """Ensure persisted ChromaDB store and evaluate all five assessment questions."""
    cfg = get_settings()
    collection, was_rebuilt = ensure_vector_store(cfg, force_rebuild=rebuild)

    mode = (
        f"Gemini ({cfg.gemini_model} + {cfg.gemini_embedding_model})"
        if cfg.use_gemini
        else f"Local Fallback ({cfg.local_embedding_model} + roberta-base-squad2)"
    )
    persistence_msg = (
        "Ingested PDF and persisted new embeddings"
        if was_rebuilt
        else "Reloaded persisted ChromaDB without regenerating embeddings"
    )

    results: list[dict] = []
    if not as_json:
        print("=" * 78)
        print("Project 5: Classical Philosophy & Statecraft Text Explorer")
        print(f"Backend   : {mode}")
        print(f"ChromaDB  : {cfg.chroma_dir} | Collection: {cfg.collection_name} ({collection.count()} chunks)")
        print(f"Status    : {persistence_msg}")
        print("=" * 78)

    for qid, question in ASSESSMENT_QUESTIONS:
        result = answer(question, settings=cfg)
        entry = {"id": qid, "question": question, **result}
        results.append(entry)

        if not as_json:
            print(f"\n[{qid}] {question}")
            print(f"Answer : {result['answer']}")
            print(f"Sources: {result['sources']}")
            print("-" * 78)

    if as_json:
        print(json.dumps(results, indent=2, ensure_ascii=False))

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Classical Philosophy & Statecraft Text Explorer (ChromaDB RAG)"
    )
    parser.add_argument(
        "--question",
        "-q",
        type=str,
        default=None,
        help="Ask a single custom question instead of running the 5 assessment questions.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuild of the ChromaDB vector store from the PDF.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print output as JSON.",
    )
    args = parser.parse_args()

    cfg = get_settings()
    if args.question:
        ensure_vector_store(cfg, force_rebuild=args.rebuild)
        output = answer(args.question, settings=cfg)
        if args.json:
            print(json.dumps(output, indent=2, ensure_ascii=False))
        else:
            print(f"Question: {args.question}")
            print(f"Answer  : {output['answer']}")
            print(f"Sources : {output['sources']}")
    else:
        run_assessment(rebuild=args.rebuild, as_json=args.json)


if __name__ == "__main__":
    main()
