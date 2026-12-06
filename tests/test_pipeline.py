import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from rag_docs_qa.chunker import chunk_text
from rag_docs_qa.pipeline import RagPipeline


class ChunkerTest(unittest.TestCase):
    def test_chunks_have_citations(self):
        chunks = chunk_text("a.md", "First para.\n\nSecond para.")
        self.assertTrue(chunks)
        self.assertEqual(chunks[0].citation, "a.md#0")


class PipelineTest(unittest.TestCase):
    def test_answer_comes_from_documents(self):
        with tempfile.TemporaryDirectory() as tmp:
            doc = os.path.join(tmp, "doc.md")
            with open(doc, "w") as fh:
                fh.write("## Leave\n\nStaff get 20 days of paid leave per year.\n")
            pipe = RagPipeline(index_path=os.path.join(tmp, "index.json"))
            self.assertEqual(pipe.ingest_file(doc), 1)
            result = pipe.ask("How many days of paid leave do staff get?")
            self.assertIn("20 days", result["answer"])
            self.assertTrue(result["sources"])


if __name__ == "__main__":
    unittest.main()
