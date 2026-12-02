import unittest

from ingest_rag_docs import CHUNK_SIZE, _chunk_text, _document_id


class RagDocumentChunkTests(unittest.TestCase):
    def test_chunks_remove_null_characters_from_extracted_pdf_text(self):
        chunks = _chunk_text("network\x00 evidence")

        self.assertEqual(chunks, ["network evidence"])

    def test_chunks_long_text_with_overlap_and_respects_size_limit(self):
        text = "network evidence " * 300

        chunks = _chunk_text(text)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= CHUNK_SIZE for chunk in chunks))
        self.assertIn(chunks[0][-100:], chunks[1])

    def test_document_chunk_ids_are_stable_and_page_specific(self):
        first = _document_id("guidance.pdf", 1, 1)

        self.assertEqual(first, _document_id("guidance.pdf", 1, 1))
        self.assertNotEqual(first, _document_id("guidance.pdf", 2, 1))


if __name__ == "__main__":
    unittest.main()
