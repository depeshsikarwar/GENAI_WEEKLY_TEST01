"""RAG retrieval and strictly grounded answer generation."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache

from pydantic import BaseModel, Field

from config import Settings, get_settings
from embeddings import get_embedding_backend
from ingest import ensure_vector_store


@dataclass(frozen=True)
class RetrievedChunk:
    """Chunk returned by ChromaDB similarity search."""

    chunk_id: str
    page: int
    text: str
    similarity: float


class _GroundedLLMOutput(BaseModel):
    found: bool = Field(description="True only if the answer is explicitly supported by the context.")
    answer: str = Field(
        description="Grounded answer using only context facts, or '[not found]' if unavailable."
    )
    used_chunk_ids: list[str] = Field(
        default_factory=list,
        description="Chunk IDs from the context that directly support the answer. Empty if not found.",
    )


_SYSTEM_PROMPT = """You are a strict retrieval-augmented question-answering engine for a classical philosophy and statecraft PDF corpus.

Rules you MUST obey without exception:
1. Answer ONLY using facts explicitly stated in the provided Context Passages.
2. NEVER use external knowledge, prior training memory, assumptions, or extrapolation.
3. If the provided Context Passages do not explicitly contain the information needed to answer the question, set `found` to false, `answer` to "[not found]", and `used_chunk_ids` to [].
4. When the answer IS present in the Context Passages, provide a clear, accurate, concise answer grounded strictly in those passages, and list ONLY the `chunk_id` values you directly relied on in `used_chunk_ids`.
5. Never invent or alter chunk IDs or page numbers."""


def retrieve_chunks(
    question: str,
    settings: Settings | None = None,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Query the persisted ChromaDB collection for top-k relevant chunks."""
    cfg = settings or get_settings()
    collection, _ = ensure_vector_store(cfg)
    backend = get_embedding_backend(cfg)

    query_vec = backend.embed_query(question)
    n_results = min(top_k or cfg.top_k, collection.count())
    if n_results <= 0:
        return []

    results = collection.query(
        query_embeddings=[query_vec],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    chunks: list[RetrievedChunk] = []
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    for doc, meta, dist in zip(docs, metas, dists):
        chunks.append(
            RetrievedChunk(
                chunk_id=str(meta["chunk_id"]),
                page=int(meta["page"]),
                text=doc,
                similarity=1.0 - float(dist),
            )
        )
    return chunks


def _format_source_ref(chunk: RetrievedChunk) -> str:
    return f"Page {chunk.page} ({chunk.chunk_id})"


def _answer_with_gemini(
    question: str,
    chunks: list[RetrievedChunk],
    cfg: Settings,
) -> dict:
    from google import genai
    from google.genai import types

    context_blocks = [
        f"[chunk_id={c.chunk_id} | page={c.page} | similarity={c.similarity:.4f}]\n{c.text}"
        for c in chunks
    ]
    user_prompt = (
        "Context Passages:\n\n"
        + "\n\n---\n\n".join(context_blocks)
        + f"\n\nQuestion: {question}"
    )

    client = genai.Client(api_key=cfg.gemini_api_key)
    response = client.models.generate_content(
        model=cfg.gemini_model,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=_SYSTEM_PROMPT,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=_GroundedLLMOutput,
        ),
    )

    parsed_dict = json.loads(response.text)
    parsed = _GroundedLLMOutput.model_validate(parsed_dict)

    cleaned_answer = parsed.answer.strip()
    if not parsed.found or cleaned_answer.lower() == "[not found]" or not cleaned_answer:
        return {"answer": "[not found]", "sources": []}

    by_id = {c.chunk_id: c for c in chunks}
    sources: list[str] = []
    seen_ids: set[str] = set()
    for cid in parsed.used_chunk_ids:
        if cid in by_id and cid not in seen_ids:
            seen_ids.add(cid)
            sources.append(_format_source_ref(by_id[cid]))

    if not sources:
        sources = [_format_source_ref(chunks[0])]

    return {"answer": cleaned_answer, "sources": sources}


@lru_cache(maxsize=1)
def _load_local_qa():
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    model_id = "deepset/roberta-base-squad2"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForQuestionAnswering.from_pretrained(model_id)
    model.eval()
    return tokenizer, model


def _extract_grounded_passage(text: str, char_start: int, char_end: int) -> str:
    """Expand a local QA span to its full grounded sentence or numbered-list block."""
    # Strip leading document banner/header and trailing compliance notes where possible.
    lines = text.splitlines()
    offset = 0
    selected_lines: list[str] = []
    in_list = False

    for line in lines:
        line_start = offset
        line_end = offset + len(line)
        offset = line_end + 1

        is_numbered = bool(re.match(r"^\s*\d+\.\s+", line))
        overlaps = line_end >= char_start and line_start <= char_end

        if overlaps:
            selected_lines.append(line)
            if is_numbered:
                in_list = True
        elif in_list and is_numbered:
            selected_lines.append(line)
        elif selected_lines and is_numbered and re.search(r":\s*$", selected_lines[-1]):
            selected_lines.append(line)
            in_list = True
        elif selected_lines:
            break

    block = "\n".join(selected_lines).strip()
    return block if block else text[char_start:char_end].strip()


def _answer_with_local_fallback(
    question: str,
    chunks: list[RetrievedChunk],
    cfg: Settings,
) -> dict:
    import torch

    candidates = [c for c in chunks if c.similarity >= cfg.min_similarity_score]
    if not candidates:
        return {"answer": "[not found]", "sources": []}

    tokenizer, model = _load_local_qa()
    best_margin = float("-inf")
    best_chunk: RetrievedChunk | None = None
    best_offsets: tuple[int, int] = (0, 0)

    for chunk in candidates:
        enc = tokenizer(
            question,
            chunk.text,
            return_tensors="pt",
            return_offsets_mapping=True,
            truncation="only_second",
            max_length=512,
        )
        offsets = enc.pop("offset_mapping")[0]
        seq_ids = enc.sequence_ids(0)
        with torch.no_grad():
            outputs = model(**enc)

        s_logits = outputs.start_logits[0]
        e_logits = outputs.end_logits[0]
        null_score = float((s_logits[0] + e_logits[0]).item())
        ctx_mask = torch.tensor([sid == 1 for sid in seq_ids])

        best_chunk_score = float("-inf")
        best_span = (0, 0)
        for si in range(len(s_logits)):
            if not ctx_mask[si]:
                continue
            for ei in range(si, min(si + 120, len(e_logits))):
                if not ctx_mask[ei]:
                    break
                score = float((s_logits[si] + e_logits[ei]).item())
                if score > best_chunk_score:
                    best_chunk_score = score
                    best_span = (si, ei)

        margin = best_chunk_score - null_score
        if margin > best_margin:
            best_margin = margin
            best_chunk = chunk
            best_offsets = (
                int(offsets[best_span[0]][0].item()),
                int(offsets[best_span[1]][1].item()),
            )

    if best_chunk is None or best_margin <= 0.0 or best_offsets[1] <= best_offsets[0]:
        return {"answer": "[not found]", "sources": []}

    grounded = _extract_grounded_passage(best_chunk.text, best_offsets[0], best_offsets[1])
    return {"answer": grounded, "sources": [_format_source_ref(best_chunk)]}


def answer(question: str, settings: Settings | None = None) -> dict:
    """Answer a question strictly from the assigned PDF using ChromaDB retrieval.

    Returns:
        {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}
    """
    if not question or not question.strip():
        return {"answer": "[not found]", "sources": []}

    cfg = settings or get_settings()
    chunks = retrieve_chunks(question, settings=cfg)
    if not chunks:
        return {"answer": "[not found]", "sources": []}

    if cfg.use_gemini:
        return _answer_with_gemini(question, chunks, cfg)

    return _answer_with_local_fallback(question, chunks, cfg)
