import contextlib
import io
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from ai.language import LSTMLanguageModel
from ai.generate import load_core
from ai.qa import answer_f1, answer_metrics, encode_example, encode_rationale, normalized, paired_comparison, prompt_tokens, supervised_loss, train
from ai.train_semantics import digest


def tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    result = Tokenizer(models.BPE())
    result.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    result.decoder = decoders.ByteLevel()
    result.train_from_iterator(["Question: first? Answer: alpha Evidence: a fact. " * 5],
                               trainers.BpeTrainer(vocab_size=280, special_tokens=["[EOS]"],
                                                   initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    return result


class QATests(unittest.TestCase):
    def test_batched_generation_preserves_separate_histories(self):
        from ai.qa import generate_answer, generate_answers
        tok = tokenizer()
        prefixes = [tok.encode(v).ids for v in ["first?", "other?", "first?", "long question?"]]
        for window in (0, 4):
            torch.manual_seed(53)
            model = LSTMLanguageModel(width=8, layers=1, vocab_size=tok.get_vocab_size(),
                                      attention_window=window, attention_heads=2).eval()
            model.text_tokenizer = tok
            expected = [generate_answer(model, p, 8, "cpu") for p in prefixes]
            self.assertEqual(generate_answers(model, prefixes, 8, "cpu", 3), expected)
            self.assertEqual(generate_answers(model, [], 8, "cpu", 3), [])
        with self.assertRaises(ValueError):
            generate_answers(model, prefixes, 8, "cpu", 0)

    def test_grading_preserves_symbols_unicode_and_blood_types(self):
        for reference in ["*", ")", "---", "the", "異世界はスマートフォンとともに", "A+", "AB+", "-3"]:
            self.assertEqual(answer_metrics(reference, {"answer": reference}), (True, 1.))
            self.assertEqual(answer_metrics("", {"answer": reference}), (False, 0.))
        for a, b in [("A+", "AB+"), ("A+", "A"), ("A-", "A+"), ("-3", "3"), ("*", ")")]:
            self.assertFalse(answer_metrics(a, {"answer": b})[0])

    def test_reference_alias_scoring_and_comparison_integrity(self):
        row = {"answer": "United States", "answers": ["United States", "USA"]}
        self.assertEqual(answer_metrics("USA", row), (True, 1.))
        self.assertEqual(answer_metrics("United Kingdom", row)[0], False)
        self.assertEqual(answer_metrics("United States", {"answer": "United States"}), (True, 1.))
        with self.assertRaisesRegex(ValueError, "absent"):
            answer_metrics("USA", {"answer": "United States", "answers": ["USA"]})
        report = {"split": "validation", "data_sha256": "same", "config": {"max_support": 1, "max_question": 1, "max_answer": 1},
                  "details": [{**row, "id": "one", "mode": "closed", "question": "Where?", "exact": True}]}
        changed = json.loads(json.dumps(report))
        changed["details"][0]["answers"] = ["United States"]
        with self.assertRaisesRegex(ValueError, "references"):
            paired_comparison(report, changed)

    def test_rationale_prediction_has_no_answer_input_and_rejects_truncation(self):
        tok = tokenizer()
        args = SimpleNamespace(max_question=32, max_rationale=64)
        row = {"question": "first?", "answer": "secret", "rationale": "a fact explains alpha"}
        x, y = encode_rationale(row, tok, args)
        boundary = next(i for i, label in enumerate(y) if label != -100)
        self.assertEqual(tok.decode(x[:boundary + 1]), "Question: first?\nExplanation:")
        self.assertEqual([v for v in y if v != -100], tok.encode(" a fact explains alpha").ids + [tok.token_to_id("[EOS]")])
        self.assertEqual(encode_rationale({**row, "answer": "another secret"}, tok, args), (x, y))
        with self.assertRaisesRegex(ValueError, "nonempty"):
            encode_rationale({**row, "rationale": ""}, tok, args)
        args.max_rationale = 1
        with self.assertRaisesRegex(ValueError, "silently truncate"):
            encode_rationale(row, tok, args)

    def test_paired_comparison_requires_same_rows_and_configuration(self):
        report = {"split": "validation", "data_sha256": "fixed",
                  "config": {"max_support": 32, "max_question": 32, "max_answer": 16},
                  "details": [{"id": str(i), "mode": "closed", "question": f"q{i}", "answer": "a",
                               "exact": False} for i in range(6)]}
        candidate = json.loads(json.dumps(report))
        for row in candidate["details"]:
            row["exact"] = True
        result = paired_comparison(candidate, report)["closed"]
        self.assertEqual(result["wins"], 6)
        self.assertEqual(result["losses"], 0)
        self.assertEqual(result["paired_exact_p"], 0.03125)
        self.assertEqual(paired_comparison(report, report)["closed"]["paired_exact_p"], 1.)
        candidate["details"].reverse()
        self.assertEqual(paired_comparison(candidate, report)["closed"]["wins"], 6)
        candidate["details"].append(candidate["details"][0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            paired_comparison(candidate, report)
        candidate["details"].pop()
        candidate["config"]["max_answer"] = 17
        with self.assertRaisesRegex(ValueError, "max_answer"):
            paired_comparison(candidate, report)
        candidate["config"]["max_answer"] = 16
        candidate["question_mode"] = "blank"
        with self.assertRaisesRegex(ValueError, "question_mode"):
            paired_comparison(candidate, report)

    def test_numeric_signs_decimals_and_token_overlap(self):
        self.assertNotEqual(normalized("-3 degrees"), normalized("3 degrees"))
        self.assertNotEqual(normalized("1.5 meters"), normalized("15 meters"))
        self.assertEqual(normalized("The Earth."), "earth")
        self.assertAlmostEqual(answer_f1("warm liquid water", "liquid water"), 0.8)

    def test_prompt_never_contains_answer_or_choices_and_eos_is_supervised(self):
        tok = tokenizer()
        args = SimpleNamespace(max_support=32, max_question=32, max_answer=32)
        row = {"question": "first?", "support": "a fact", "answer": "alpha", "distractors": ["beta"]}
        other = {**row, "answer": "different", "distractors": ["private"]}
        self.assertEqual(prompt_tokens(row, tok, True), prompt_tokens(other, tok, True))
        x, y = encode_example(row, tok, True, args)
        self.assertEqual(len(x), len(y))
        self.assertEqual(y[-1], tok.token_to_id("[EOS]"))
        suffix = tok.encode(" alpha").ids + [tok.token_to_id("[EOS]")]
        self.assertEqual([token for token in y if token != -100], suffix)
        self.assertEqual(tok.decode(x[-len(suffix) + 1:]), " alpha")

    def test_padding_does_not_affect_supervised_loss(self):
        model = LSTMLanguageModel(width=8, layers=1, vocab_size=16)
        a = ([1, 2, 3], [-100, 3, 4])
        b = ([1, 2, 3, 4, 5], [-100, -100, -100, -100, 6])
        device = torch.device("cpu")
        expected = (supervised_loss(model, [a], device) * 2 + supervised_loss(model, [b], device)) / 3
        torch.testing.assert_close(supervised_loss(model, [a, b], device), expected)

    def test_five_choices_and_blank_question_generation(self):
        from ai.qa import evaluate
        tok = tokenizer()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = LSTMLanguageModel(width=8, layers=1, vocab_size=tok.get_vocab_size())
            checkpoint = root / "core.pt"
            torch.save({"model": model.state_dict(), "width": 8, "layers": 1,
                        "vocab_size": tok.get_vocab_size(), "tokenizer_json": tok.to_str()}, checkpoint)
            rows = [{"id": str(i), "question": f"question {i}?", "support": "", "answer": "alpha",
                     "answers": ["alpha", "alias"],
                     "distractors": ["one", "two", "three", "four"]} for i in range(3)]
            path = root / "validation.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            (root / "metadata.json").write_text(json.dumps({"sha256": {path.name: digest(path)}}))
            args = SimpleNamespace(checkpoint=checkpoint, data=root, split="validation", examples=3,
                                   max_support=32, max_question=32, max_answer=4, multiple_choice=True,
                                   generation_batch_size=16,
                                   question_mode="blank", replay_data=None, output=root / "report.json")
            with contextlib.redirect_stdout(io.StringIO()):
                evaluate(args)
            result = json.loads(args.output.read_text())
            self.assertEqual(result["question_mode"], "blank")
            self.assertTrue(all(r["answers"] == ["alpha", "alias"] for r in result["details"]))
            self.assertEqual(len({r["prediction"] for r in result["details"]}), 1)
            self.assertTrue(all(len(r["choice_scores"]) == 5 for r in result["details"]))
            self.assertTrue(all(r["choice_label"] in range(5) for r in result["details"]))
            from ai.qa_report_audit import audit
            audit_args = SimpleNamespace(reports=root, output=root / "audit.json", examples=3)
            with contextlib.redirect_stdout(io.StringIO()):
                audit(audit_args)
            self.assertEqual(json.loads(audit_args.output.read_text())["status"], "passed")
            with patch("ai.qa_report_audit.generate_answer", return_value=("different singleton", False)), contextlib.redirect_stdout(io.StringIO()):
                audit(audit_args)
            checks = json.loads(audit_args.output.read_text())["checks"]["report.json"]
            self.assertEqual(checks["identical_full_batch_answers"], 3)
            self.assertEqual(len(checks["singleton_batch_differences"]), 3)
            with patch("ai.qa_report_audit.generate_answers", return_value=[("wrong batch", False)] * 3):
                with self.assertRaisesRegex(ValueError, "recorded batching"):
                    audit(audit_args)
            result["details"][0]["answers"] = ["alpha"]
            args.output.write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError, "aliases"):
                audit(audit_args)
            result["details"][0]["answers"] = ["alpha", "alias"]
            result["details"][0]["choice_scores"][0] += 1.
            args.output.write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError, "choice scores"):
                audit(audit_args)

    def test_distillation_context_excludes_future_answer_tokens(self):
        model = LSTMLanguageModel(width=8, layers=1, vocab_size=16,
                                  attention_window=4, attention_heads=2)
        device = torch.device("cpu")
        a = ([1, 2, 3, 4], [-100, -100, 4, 5])
        b = ([1, 2, 3, 8, 9], [-100, -100, 8, 9, 10])
        _, first = supervised_loss(model, [a], device, return_context=True)
        _, second = supervised_loss(model, [b], device, return_context=True)
        torch.testing.assert_close(first, second)
        expected, _ = model.hidden_advance(torch.tensor([[1, 2, 3]]))
        torch.testing.assert_close(first, expected[:, -1])

    def test_resume_restores_qa_and_replay_rng_and_rejects_changed_objective(self):
        tok = tokenizer()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            replay, data = root / "replay", root / "qa"
            replay.mkdir()
            data.mkdir()
            (replay / "tokenizer.json").write_text(tok.to_str())
            torch.save([torch.arange(80, dtype=torch.int32)], replay / "train.pt")
            torch.save([torch.arange(80, dtype=torch.int32).flip(0)], replay / "validation.pt")
            torch.manual_seed(42)
            model = LSTMLanguageModel(width=8, layers=1, vocab_size=tok.get_vocab_size())
            torch.save({"model": model.state_dict(), "width": 8, "layers": 1,
                        "vocab_size": tok.get_vocab_size(), "tokenizer_json": tok.to_str()}, root / "base.pt")
            for split, question in (("train", "first?"), ("development", "second?"), ("validation", "heldout?")):
                row = {"id": split, "question": question, "support": "a fact", "answer": "alpha", "source_id": split,
                       "rationale": "a fact explains alpha"}
                (data / f"{split}.jsonl").write_text(json.dumps(row) + "\n")
            (data / "metadata.json").write_text(json.dumps({"sha256": {f"{s}.jsonl": digest(data / f"{s}.jsonl")
                                                                       for s in ("train", "development", "validation")}}))
            qa_replay = root / "qa-replay"
            qa_replay.mkdir()
            for split, question in (("train", "replay question?"), ("development", "replay development?"),
                                    ("validation", "replay validation?")):
                row = {"id": split, "question": question, "support": "", "answer": "first", "source_id": f"replay-{split}"}
                (qa_replay / f"{split}.jsonl").write_text(json.dumps(row) + "\n")
            (qa_replay / "metadata.json").write_text(json.dumps({"sha256": {f"{s}.jsonl": digest(qa_replay / f"{s}.jsonl")
                                                                             for s in ("train", "development", "validation")}}))

            def args(output, steps, resume=None):
                return SimpleNamespace(output=root / output, steps=steps, resume=resume, init=root / "base.pt",
                                       data=data, replay_data=replay, device="cpu", seed=42, lr=0.001,
                                       batch_size=2, replay_batch_size=2, seq_length=8, max_support=32,
                                       max_question=32, max_answer=32, max_data_bytes=100000,
                                       dev_examples=1, replay_weight=0.5, grounded_rate=0.5, log_every=1, save_every=1,
                                       attention_window=4, attention_heads=2, rationale_task=True,
                                       qa_replay_data=qa_replay, qa_replay_weight=1., qa_replay_batch_size=2,
                                       rationale_weight=0.5, max_rationale=64, answer_start_weight=4.)

            with contextlib.redirect_stdout(io.StringIO()):
                train(args("full", 4))
                train(args("part", 2))
                train(args("resumed", 4, root / "part/latest.pt"))
            full = torch.load(root / "full/checkpoint.pt", weights_only=True)
            resumed = torch.load(root / "resumed/checkpoint.pt", weights_only=True)
            for key, value in full["model"].items():
                torch.testing.assert_close(value, resumed["model"][key], rtol=0, atol=0)
            self.assertEqual(full["qa_rng"], resumed["qa_rng"])
            self.assertEqual(full["qa_replay_rng"], resumed["qa_replay_rng"])
            self.assertEqual(full["rng"], resumed["rng"])
            bad_weight = args("wrong-weight", 4, root / "part/latest.pt")
            bad_weight.qa_weight = 0.
            with self.assertRaisesRegex(ValueError, "qa_weight"):
                train(bad_weight)
            bad_start = args("wrong-start", 4, root / "part/latest.pt")
            bad_start.answer_start_weight = 1.
            with self.assertRaisesRegex(ValueError, "answer_start_weight"):
                train(bad_start)
            bad_replay = args("wrong-replay", 4, root / "part/latest.pt")
            bad_replay.qa_replay_weight = .5
            with self.assertRaisesRegex(ValueError, "qa_replay_weight"):
                train(bad_replay)
            replay_path = qa_replay / "train.jsonl"
            replay_original = replay_path.read_text()
            bad_row = json.loads(replay_original)
            bad_row["question"] = "heldout?"
            replay_path.write_text(json.dumps(bad_row) + "\n")
            replay_metadata = json.loads((qa_replay / "metadata.json").read_text())
            replay_metadata["sha256"]["train.jsonl"] = digest(replay_path)
            (qa_replay / "metadata.json").write_text(json.dumps(replay_metadata))
            with self.assertRaisesRegex(ValueError, "heldout questions"):
                train(args("leak", 1))
            replay_path.write_text(replay_original)
            replay_metadata["sha256"]["train.jsonl"] = digest(replay_path)
            (qa_replay / "metadata.json").write_text(json.dumps(replay_metadata))
            bad_rationale = args("wrong-rationale", 4, root / "part/latest.pt")
            bad_rationale.rationale_weight = 0.
            with self.assertRaisesRegex(ValueError, "rationale_weight"):
                train(bad_rationale)

            # A replay-only control must be independent of withheld QA labels.
            zero = args("zero-one", 2)
            zero.qa_weight = 0.
            zero.rationale_weight = 0.
            with contextlib.redirect_stdout(io.StringIO()):
                train(zero)
            no_replay = args("zero-without-task-replay", 2)
            no_replay.qa_weight = 0.
            no_replay.rationale_weight = 0.
            no_replay.qa_replay_data = None
            no_replay.qa_replay_weight = 0.
            with contextlib.redirect_stdout(io.StringIO()):
                train(no_replay)
            with_task, without_task = [torch.load(root / f"{name}/checkpoint.pt", weights_only=True)
                                       for name in ("zero-one", "zero-without-task-replay")]
            self.assertTrue(any(not torch.equal(v, without_task["model"][k]) for k, v in with_task["model"].items()))
            path = data / "train.jsonl"
            changed = json.loads(path.read_text())
            changed["answer"] = "a fact first"
            changed["rationale"] = "first alpha fact"
            path.write_text(json.dumps(changed) + "\n")
            metadata = json.loads((data / "metadata.json").read_text())
            metadata["sha256"]["train.jsonl"] = digest(path)
            (data / "metadata.json").write_text(json.dumps(metadata))
            zero = args("zero-two", 2)
            zero.qa_weight = 0.
            zero.rationale_weight = 0.
            with contextlib.redirect_stdout(io.StringIO()):
                train(zero)
            left, right = [torch.load(root / f"{name}/checkpoint.pt", weights_only=True) for name in ("zero-one", "zero-two")]
            for key in left["model"]:
                torch.testing.assert_close(left["model"][key], right["model"][key], rtol=0, atol=0)
            # Restore the original train fixture for subsequent distillation checks.
            changed["answer"] = "alpha"
            changed["rationale"] = "a fact explains alpha"
            path.write_text(json.dumps(changed) + "\n")
            metadata["sha256"]["train.jsonl"] = digest(path)
            (data / "metadata.json").write_text(json.dumps(metadata))
            changed = args("bad", 4, root / "part/latest.pt")
            changed.grounded_rate = 0.0
            with self.assertRaisesRegex(ValueError, "grounded_rate"):
                train(changed)

            features = root / "features"
            features.mkdir()
            row = json.loads((data / "train.jsonl").read_text())
            metadata = {"split": "train", "qa_train_sha256": digest(data / "train.jsonl"),
                        "student_tokenizer_sha256": digest(replay / "tokenizer.json"),
                        "max_support": 32, "max_question": 32, "teacher_width": 4}
            vectors = torch.randn(1, 2, 4)
            torch.save({"vectors": vectors, "mean": torch.zeros(2, 4), "std": torch.ones(2, 4),
                        "ids": ["train"], "metadata": metadata,
                        "prefix_sha256": [hashlib.sha256(tok.decode(prompt_tokens(row, tok, mode, 32, 32)).encode()).hexdigest()
                                          for mode in (False, True)]}, features / "features.pt")
            metadata["features_sha256"] = digest(features / "features.pt")
            (features / "metadata.json").write_text(json.dumps(metadata))

            def distill_args(output, steps, resume=None):
                result = args(output, steps, resume)
                result.teacher_features = features
                result.distillation_weight = 0.5
                return result

            with contextlib.redirect_stdout(io.StringIO()):
                train(distill_args("distill-full", 4))
                train(distill_args("distill-part", 2))
                train(distill_args("distill-resumed", 4, root / "distill-part/latest.pt"))
            full = torch.load(root / "distill-full/checkpoint.pt", weights_only=True)
            resumed = torch.load(root / "distill-resumed/checkpoint.pt", weights_only=True)
            for group in ("model", "distillation_projection"):
                for key, value in full[group].items():
                    torch.testing.assert_close(value, resumed[group][key], rtol=0, atol=0)
            self.assertEqual(full["rng"], resumed["rng"])
            self.assertEqual(full["qa_rng"], resumed["qa_rng"])
            student = load_core(root / "distill-full/checkpoint.pt", torch.device("cpu"))
            self.assertEqual(set(student.state_dict()), set(full["model"]))
            torch.testing.assert_close(full["torch_rng"], resumed["torch_rng"], rtol=0, atol=0)
            from ai.distillation import load_targets

            cache = torch.load(features / "features.pt", weights_only=True)
            cache["prefix_sha256"].reverse()
            torch.save(cache, features / "features.pt")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_targets(features, [row], tok, distill_args("unused", 1))
            metadata["features_sha256"] = digest(features / "features.pt")
            (features / "metadata.json").write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "prefix differs"):
                load_targets(features, [row], tok, distill_args("unused", 1))
            metadata["max_question"] = 31
            (features / "metadata.json").write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "max_question"):
                train(distill_args("invalid-cache", 1))

            def epochs(output, steps, resume=None):
                result=args(output, steps, resume)
                result.qa_sampling='paired_epochs'
                return result

            with contextlib.redirect_stdout(io.StringIO()):
                train(epochs('epochs-full',4))
                train(epochs('epochs-part',2))
                train(epochs('epochs-resume',4,root/'epochs-part/latest.pt'))
            full=torch.load(root/'epochs-full/checkpoint.pt',weights_only=True)
            resumed=torch.load(root/'epochs-resume/checkpoint.pt',weights_only=True)
            for key,value in full['model'].items():
                torch.testing.assert_close(value,resumed['model'][key],rtol=0,atol=0)
            self.assertEqual(full['qa_sampler'],resumed['qa_sampler'])
            self.assertEqual(full['qa_rng'],resumed['qa_rng'])
            self.assertEqual(full['rng'],resumed['rng'])
            self.assertEqual(full['optimizer']['param_groups'],resumed['optimizer']['param_groups'])
            for key,state in full['optimizer']['state'].items():
                for name,value in state.items():
                    torch.testing.assert_close(value,resumed['optimizer']['state'][key][name],rtol=0,atol=0)
            changed=args('epochs-bad',4,root/'epochs-part/latest.pt')
            with self.assertRaisesRegex(ValueError,'qa_sampling'):
                train(changed)
            changed=epochs('epochs-rate-bad',4)
            changed.grounded_rate=.7
            with self.assertRaisesRegex(ValueError,'grounded-rate'):
                train(changed)


if __name__ == "__main__":
    unittest.main()
