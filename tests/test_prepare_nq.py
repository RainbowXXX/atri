import unittest
import contextlib
import io
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

from ai.prepare_nq import partition, record


class NaturalQuestionTests(unittest.TestCase):
    def test_source_audit_rejects_reference_tampering_even_with_new_file_hash(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from ai import nq_audit
        from ai.train_semantics import digest
        raw = [{"question": f"Who is person {i}?", "answer": [f"name {i}", f"alias {i}"]} for i in range(100)]
        validation = [{"question": "Who is person 0?", "answer": ["name 0", "alias 0"]}]
        data, _ = partition(raw, validation, 42)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, prepared = root / "source", root / "prepared"
            source.mkdir()
            prepared.mkdir()
            for split, rows in (("train", raw), ("validation", validation)):
                pq.write_table(pa.Table.from_pylist(rows), source / f"{split}.parquet")
            hashes = {p.name: digest(p) for p in source.iterdir()}
            for split, rows in data.items():
                (prepared / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            metadata = {"revision": nq_audit.REVISION, "counts": {s: len(r) for s, r in data.items()},
                        "sha256": {p.name: digest(p) for p in prepared.iterdir()}}
            (prepared / "metadata.json").write_text(json.dumps(metadata))
            argv = ["nq-audit", "--data", str(prepared), "--source", str(source), "--output", str(root / "audit.json")]
            with patch.object(nq_audit, "HASHES", hashes), patch("sys.argv", argv), contextlib.redirect_stdout(io.StringIO()):
                nq_audit.main()
                self.assertEqual(json.loads((root / "audit.json").read_text())["status"], "passed")
                data["validation"][0]["answers"] = ["name 0"]
                path = prepared / "validation.jsonl"
                path.write_text(json.dumps(data["validation"][0]) + "\n")
                metadata["sha256"][path.name] = digest(path)
                (prepared / "metadata.json").write_text(json.dumps(metadata))
                with self.assertRaisesRegex(ValueError, "Reference"):
                    nq_audit.main()

    def test_official_references_and_question_exclusion(self):
        raw = [{"question": f"Who is person {i}?", "answer": [f"name {i}", f"alias {i}", f"name {i}"]}
               for i in range(100)]
        validation = [{"question": raw[0]["question"].upper(), "answer": ["name 0"]}]
        data, removed = partition(raw + [raw[1]], validation, 42)
        self.assertEqual(removed, 2)
        self.assertEqual(record(raw[1], "train", 1)["answers"], ["name 1", "alias 1"])
        self.assertEqual(record(raw[1], "train", 1)["answer"], "name 1")
        ids = [{r["source_id"] for r in data[s]} for s in ("train", "development", "validation")]
        self.assertTrue(ids[0].isdisjoint(ids[1]) and (ids[0] | ids[1]).isdisjoint(ids[2]))
        self.assertEqual(partition(raw + [raw[1]], validation, 42), (data, removed))

    def test_malformed_reference_list_is_rejected(self):
        for answers in ([], "single string", [""], [None]):
            with self.assertRaises(ValueError):
                record({"question": "Who?", "answer": answers}, "train", 0)
