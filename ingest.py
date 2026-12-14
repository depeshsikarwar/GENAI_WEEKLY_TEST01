"""PDF ingestion, overlapping text chunking, and persisted ChromaDB indexing."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import chromadb
from pypdf import PdfReader

from config import Settings, get_settings
from embeddings import get_embedding_backend


@dataclass(frozen=True)
class TextChunk:
    """Single text chunk with source page and unique chunk identifier."""

    chunk_id: str
    page: int
    chunk_index: int
    text: str


def _normalize_text(raw_text: str) -> str:
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Extract normalized text for each 1-indexed page of the PDF."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"Assigned PDF not found at: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    pages: list[tuple[int, str]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        extracted = _normalize_text(page.extract_text() or "")
        if extracted:
            pages.append((page_num, extracted))
    return pages


def _split_text_with_overlap(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text along natural boundaries (paragraphs, lines, spaces) with overlap."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer breaking on paragraph, newline, or whitespace near the end of the window.
            min_split = start + int(chunk_size * 0.5)
            split_pos = -1
            for sep in ("\n\n", "\n", ". ", " "):
                candidate = text.rfind(sep, min_split, end)
                if candidate != -1:
                    split_pos = candidate + len(sep)
                    break
            if split_pos > start:
                end = split_pos

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break

        next_start = max(end - chunk_overlap, start + 1)
        if next_start < end:
            # Advance to a clean word boundary inside the overlap region when possible.
            space_pos = text.find(" ", next_start, end)
            if space_pos != -1:
                next_start = space_pos + 1
        start = next_start

    return chunks


def chunk_pages(
    pages: list[tuple[int, str]],
    chunk_size: int,
    chunk_overlap: int,
) -> list[TextChunk]:
    """Divide extracted PDF pages into overlapping TextChunk objects."""
    all_chunks: list[TextChunk] = []
    for page_num, page_text in pages:
        pieces = _split_text_with_overlap(page_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for idx, piece in enumerate(pieces):
            all_chunks.append(
                TextChunk(
                    chunk_id=f"p{page_num}_c{idx}",
                    page=page_num,
                    chunk_index=idx,
                    text=piece,
                )
            )
    return all_chunks


def get_chroma_client(settings: Settings) -> chromadb.ClientAPI:
    """Open a persistent ChromaDB client on disk."""
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(settings.chroma_dir))


def ensure_vector_store(
    settings: Settings | None = None,
    force_rebuild: bool = False,
) -> tuple[chromadb.Collection, bool]:
    """Load persisted ChromaDB collection or ingest & embed the PDF if not yet persisted.

    Returns:
        (collection, rebuilt): rebuilt is True if ingestion/embedding ran, False if reloaded.
    """
    cfg = settings or get_settings()
    client = get_chroma_client(cfg)

    if force_rebuild:
        try:
            client.delete_collection(name=cfg.collection_name)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=cfg.collection_name,
        metadata={"hnsw:space": "cosine", "source_pdf": cfg.pdf_path.name},
    )

    if collection.count() > 0 and not force_rebuild:
        return collection, False

    pages = load_pdf_pages(cfg.pdf_path)
    chunks = chunk_pages(pages, chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap)
    if not chunks:
        raise RuntimeError(f"No text chunks extracted from {cfg.pdf_path}")

    backend = get_embedding_backend(cfg)
    texts = [chunk.text for chunk in chunks]
    vectors = backend.embed_documents(texts)

    collection.add(
        ids=[chunk.chunk_id for chunk in chunks],
        documents=texts,
        embeddings=vectors,
        metadatas=[
            {
                "page": chunk.page,
                "chunk_id": chunk.chunk_id,
                "chunk_index": chunk.chunk_index,
                "source": cfg.pdf_path.name,
            }
            for chunk in chunks
        ],
    )
    return collection, True


if __name__ == "__main__":
    cfg = get_settings()
    col, was_rebuilt = ensure_vector_store(cfg)
    action = "Built and persisted" if was_rebuilt else "Reloaded persisted"
    print(f"{action} collection '{cfg.collection_name}' with {col.count()} chunks at {cfg.chroma_dir}")
