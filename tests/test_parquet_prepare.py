import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from ai.fineweb import parquet_rows, prepare


class ParquetPreparationTests(unittest.TestCase):
    def test_bounded_parquet_sample_preserves_text_and_columns(self):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest("FineWeb optional dependencies are not installed")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = [{"text": f"Document {i}: example text.", "id": str(i),
                        "url": "https://example.org", "irrelevant": "ignored"} for i in range(100)]
            pq.write_table(pa.Table.from_pylist(records), root / "sample.parquet")
            reader = parquet_rows(str(root / "sample.parquet"))
            self.assertEqual(set(next(reader)), {"text", "id", "url"})
            reader.close()
            args = argparse.Namespace(output=root / "data", data_file=str(root / "sample.parquet"),
                                      config="local", revision="local", max_scan=100, documents=50,
                                      max_bytes=10000, max_document_bytes=1000)
            with contextlib.redirect_stdout(io.StringIO()):
                prepare(args)
            train = [json.loads(row) for row in (args.output / "train.jsonl").read_text().splitlines()]
            val = [json.loads(row) for row in (args.output / "validation.jsonl").read_text().splitlines()]
            self.assertEqual(len(train) + len(val), 50)
            self.assertTrue(val)
            self.assertFalse({row["sha256"] for row in train} & {row["sha256"] for row in val})
            with self.assertRaisesRegex(ValueError, "already contains"):
                prepare(args)
            args.output = root / "edu"
            args.dataset = "HuggingFaceFW/fineweb-edu"
            args.exclude_data = [root / "data"]
            with contextlib.redirect_stdout(io.StringIO()):
                prepare(args)
            metadata = json.loads((args.output / "metadata.json").read_text())
            self.assertEqual(metadata["dataset"], args.dataset)
            self.assertEqual(metadata["excluded_rows"], 50)
            self.assertEqual(len(metadata["exclusion_sha256"]), 2)
            old = {row["sha256"] for row in train + val}
            new = {json.loads(line)["sha256"] for split in ("train", "validation")
                   for line in (args.output / f"{split}.jsonl").read_text().splitlines()}
            self.assertFalse(old & new)


if __name__ == "__main__":
    unittest.main()
