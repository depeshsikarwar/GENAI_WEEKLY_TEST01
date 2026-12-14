"""Unit and integration tests for Classical Philosophy & Statecraft Text Explorer."""

from __future__ import annotations

import unittest

from config import get_settings
from ingest import chunk_pages, ensure_vector_store, load_pdf_pages
from rag import answer


class TestStatecraftRAG(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.settings = get_settings()
        cls.collection, _ = ensure_vector_store(cls.settings)

    def test_pdf_ingestion_has_50_pages(self) -> None:
        pages = load_pdf_pages(self.settings.pdf_path)
        self.assertEqual(len(pages), 50)

    def test_chunking_produces_overlapping_chunks_with_metadata(self) -> None:
        pages = load_pdf_pages(self.settings.pdf_path)
        chunks = chunk_pages(
            pages,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        self.assertGreater(len(chunks), 50)
        self.assertTrue(all(c.page >= 1 and c.chunk_id.startswith(f"p{c.page}_") for c in chunks))

    def test_chromadb_persistence_reloads_without_rebuilding(self) -> None:
        collection, rebuilt = ensure_vector_store(self.settings, force_rebuild=False)
        self.assertFalse(rebuilt)
        self.assertEqual(collection.count(), self.collection.count())

    def test_q1_saptanga_limbs(self) -> None:
        res = answer(
            "According to the Saptanga theory section of the provided text, "
            "what are the seven constituent limbs (Prakritis) of a sovereign state?"
        )
        for limb in ("Swamin", "Amatya", "Janapada", "Durga", "Kosha", "Danda", "Mitra"):
            self.assertIn(limb, res["answer"])
        self.assertTrue(any("Page 8" in src for src in res["sources"]))

    def test_q2_battle_of_plassey_not_found(self) -> None:
        res = answer(
            "In which year was the Battle of Plassey fought between the British East India Company "
            "and the Nawab of Bengal?"
        )
        self.assertEqual(res["answer"], "[not found]")
        self.assertEqual(res["sources"], [])

    def test_q3_dutas_categories(self) -> None:
        res = answer(
            "How many categories of envoys (Dutas) are identified in the text according to their "
            "level of authority, and what are their designations?"
        )
        self.assertIn("three", res["answer"].lower())
        for designation in ("Nisrishtarthah", "Parimitarthah", "Shasanaharah"):
            self.assertIn(designation, res["answer"])
        self.assertTrue(any("Page 19" in src for src in res["sources"]))

    def test_q4_sthitaprajna_metaphor(self) -> None:
        res = answer(
            "What metaphor does Chapter 2 of the provided text use to explain how a person of "
            "steady wisdom (Sthitaprajna) withdraws their senses from sense objects?"
        )
        self.assertIn("tortoise", res["answer"].lower())
        self.assertTrue(any("Page 36" in src for src in res["sources"]))

    def test_q5_2024_election_not_found(self) -> None:
        res = answer("Which political coalition won the 2024 Indian General Election?")
        self.assertEqual(res["answer"], "[not found]")
        self.assertEqual(res["sources"], [])


if __name__ == "__main__":
    unittest.main()
