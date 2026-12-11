import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rag_documents", ROOT / "analysis/rag_documents.py")
rag = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rag)


class DocumentPreparationTests(unittest.TestCase):
    def test_blank_or_nul_only_pages_are_excluded(self):
        for text in ["", " \t\n", "\x00\x00\r\n"]:
            self.assertIsNone(rag.sanitize_page(text, {"page": 0}))

    def test_text_and_nested_metadata_are_cleaned_without_mutation(self):
        metadata = {"source": "guide\x00.pdf", "extra": ["a\x00b", {"note": "x\ry"}], "page": 0}
        result = rag.sanitize_page("first\x00line\r\nsecond\rthird", metadata)
        self.assertEqual(result["page_content"], "first line\nsecond\nthird")
        self.assertEqual(result["metadata"]["extra"], ["a b", {"note": "x\ny"}])
        self.assertEqual(metadata["source"], "guide\x00.pdf")

    def test_invalid_metadata_fails_before_database_ingestion(self):
        for metadata in [{"score": float("nan")}, {"value": b"bytes"}, {1: "value"}]:
            with self.assertRaises(TypeError):
                rag.sanitize_page("nonempty", metadata)
        with self.assertRaises(ValueError):
            rag.sanitize_page("text", {"a\x00b": 1, "a b": 2})

    def test_context_preserves_retrieval_order_and_readable_source_pages(self):
        records = [
            rag.sanitize_page("first", {"source": "guide-a.pdf", "page": 0}),
            rag.sanitize_page("second", {"source": "guide-b.pdf", "page": 12}),
        ]
        result = rag.format_context(records)
        self.assertIn("[1] first\nSource: guide-a.pdf; page: 1", result)
        self.assertIn("[2] second\nSource: guide-b.pdf; page: 13", result)
        self.assertEqual(rag.format_context([]), "")


if __name__ == "__main__":
    unittest.main()
