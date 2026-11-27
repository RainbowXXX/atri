import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from ai.stories import prepare


class StoryTests(unittest.TestCase):
    def test_official_splits_deduplicated_without_truncation(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split, values in (("train", ["same", "same", "train one", "train two"]),
                                  ("validation", ["same", "valid one"])):
                pq.write_table(pa.table({"text": values}), root / f"{split}.parquet")
            args = argparse.Namespace(output=root / "raw", train_file=root / "train.parquet",
                                      validation_file=root / "validation.parquet", train_documents=2,
                                      validation_documents=2, max_scan=10, max_bytes=100,
                                      endpoint="https://unused")
            with contextlib.redirect_stdout(io.StringIO()):
                prepare(args)
            train = [json.loads(line) for line in (args.output / "train.jsonl").read_text().splitlines()]
            validation = [json.loads(line) for line in (args.output / "validation.jsonl").read_text().splitlines()]
            self.assertEqual([row["text"] for row in train], ["train one", "train two"])
            self.assertFalse({r["sha256"] for r in train} & {r["sha256"] for r in validation})
            self.assertTrue(all(r["official_split"] == "validation" for r in validation))
            with self.assertRaisesRegex(ValueError, "empty"):
                prepare(args)


if __name__ == "__main__":
    unittest.main()
