import unittest

from ingestion.chunker import split_pages_into_chunks
from ingestion.pdf_loader import PageDocument


class ChunkerImportTest(unittest.TestCase):
    def test_split_pages_into_chunks_works(self) -> None:
        pages = [PageDocument(source_file="sample.pdf", page_number=1, text="Alpha beta gamma delta.")]
        chunks = split_pages_into_chunks(pages, chunk_size=20, chunk_overlap=0)
        self.assertGreaterEqual(len(chunks), 1)
        self.assertIn("Alpha", chunks[0].text)


if __name__ == "__main__":
    unittest.main()
