import unittest

from ai.prepare_commonsense_qa import partition, record


def row(index, concept, question=None):
    return {"id": str(index), "question": question or f"Where is item {index}?", "question_concept": concept,
            "choices": {"label": list("ABCDE"), "text": [f"answer {i}" for i in range(5)]}, "answerKey": "E"}


class PreparationTests(unittest.TestCase):
    def test_option_free_records_and_concept_group_isolation(self):
        train = [row(i, f"concept{i // 2}") for i in range(100)]
        validation = [row(1000, "validation", train[0]["question"])]
        data, removed = partition(train, validation, 42)
        self.assertEqual(removed, 1)
        self.assertFalse({r["source_id"] for r in data["train"]} & {r["source_id"] for r in data["development"]})
        self.assertFalse({r["question"] for r in data["train"] + data["development"]} & {validation[0]["question"]})
        self.assertEqual(record(train[0], "train")["answer"], "answer 4")
        self.assertEqual(len(record(train[0], "train")["distractors"]), 4)
        self.assertEqual(record(train[0], "train")["support"], "")
        self.assertEqual(partition(train, validation, 42), (data, removed))

    def test_invalid_choice_label_and_duplicate_ids_rejected(self):
        bad = row(0, "concept")
        bad["answerKey"] = "X"
        with self.assertRaisesRegex(ValueError, "choice schema"):
            record(bad, "train")
        with self.assertRaisesRegex(ValueError, "Duplicate training"):
            partition([row(0, "concept", "question one"), row(0, "concept", "question two")], [row(9, "other")], 42)
