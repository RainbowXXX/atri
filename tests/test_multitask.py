import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from ai.fineweb import WindowSampler
from ai.language import LSTMLanguageModel
from ai.multitask import combined_objective, encode_choices, encode_task, train
from ai.multitask_audit import audit, compare
from ai.train_semantics import digest


def make_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator([
        "Question: Answer: Evidence: Goal: Solution: Context: Continuation: "
        "A person pours water into a cup. She drinks water. The answer is a safe action. "
        "A person examines an object and then puts it away."
    ] * 10, trainers.BpeTrainer(vocab_size=300, special_tokens=["[EOS]"],
                               initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    return tokenizer


def write_split(directory, split, rows):
    path = directory / f"{split}.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return digest(path)


class MultiTaskTests(unittest.TestCase):
    def test_choice_encoding_keeps_all_options_and_masks_prefix(self):
        tokenizer = make_tokenizer()
        piqa = {"ctx": "Wash your hands", "endings": ["with soap", "with sand"], "label": 0}
        hella = {"ctx": "A person pours water into a cup.",
                 "endings": [" She drinks water.", " The cup is a car.", " Nothing happens.", " It is blue."],
                 "label": 0}
        limits = SimpleNamespace(max_question=32, max_support=64, max_answer=32,
                                 piqa_context=64, piqa_target=32, hellaswag_context=64, hellaswag_target=32)
        for task, row in (("piqa", piqa), ("hellaswag", hella)):
            prefix, choices, label = encode_choices(task, row, tokenizer, limits)
            self.assertEqual(label, 0)
            self.assertEqual(len(choices), 2 if task == "piqa" else 4)
            self.assertTrue(all(choice[-1] == tokenizer.token_to_id("[EOS]") for choice in choices))
            x, y = encode_task(task, row, tokenizer, limits)
            boundary = next(i for i, target in enumerate(y) if target != -100)
            self.assertEqual(x[:boundary + 1], prefix)
            self.assertEqual([v for v in y if v != -100], choices[label])

    def test_native_choice_format_is_exact_context_and_suffix_without_eos(self):
        tokenizer = make_tokenizer()
        limits = SimpleNamespace(max_question=1, max_support=1, max_answer=1,
                                 piqa_context=64, piqa_target=64, hellaswag_context=64,
                                 hellaswag_target=64, native_choice_format=True)
        rows = (("piqa", {"ctx": "Wash your hands", "endings": ["with soap", "with sand"], "label": 0}),
                ("hellaswag", {"ctx": "A person pours water into a cup.",
                               "endings": ["She drinks water.", "The cup is a car.",
                                           "Nothing happens.", "It is blue."], "label": 0}))
        for task, row in rows:
            prefix, choices, label = encode_choices(task, row, tokenizer, limits)
            self.assertEqual(prefix, tokenizer.encode(row["ctx"]).ids)
            self.assertTrue(all(choice == tokenizer.encode(" " + ending).ids for choice, ending in zip(choices, row["endings"])))
            self.assertNotIn(tokenizer.token_to_id("[EOS]"), choices[label])
            x, y = encode_task(task, row, tokenizer, limits)
            self.assertEqual(x[:len(prefix)], prefix)
            self.assertEqual([token for token in y if token != -100], choices[label])

    def test_auxiliary_loss_is_only_added_for_candidate(self):
        qa = {"nq": torch.tensor(1., requires_grad=True),
              "commonsense": torch.tensor(2., requires_grad=True),
              "sciq": torch.tensor(3., requires_grad=True)}
        aux = {"piqa": torch.tensor(4., requires_grad=True),
               "hellaswag": torch.tensor(6., requires_grad=True)}
        replay = torch.tensor(8., requires_grad=True)
        base = combined_objective(qa, aux, replay, .5, .25, False)
        full = combined_objective(qa, aux, replay, .5, .25, True)
        torch.testing.assert_close(base, torch.tensor(2. + 2.))
        torch.testing.assert_close(full, torch.tensor(2. + 2.5 + 2.))
        gradients = torch.autograd.grad(base, [qa["nq"], *aux.values(), replay], allow_unused=True)
        self.assertIsNotNone(gradients[0])
        self.assertEqual(gradients[1:3], (None, None))
        self.assertEqual(gradients[3].item(), .25)

    def _fixture(self, root):
        tokenizer = make_tokenizer()
        sources = {task: root / task for task in ("nq", "commonsense", "sciq", "piqa", "hellaswag")}
        for task, directory in sources.items():
            directory.mkdir()
            splits = {"train": [], "development": [], "validation": []}
            if task == "sciq":
                splits["test"] = []
            for split, rows in splits.items():
                for index in range(2 if split != "validation" else 1):
                    ident = f"{task}-{split}-{index}"
                    if task in {"nq", "commonsense", "sciq"}:
                        row = {"id": ident, "question": f"{ident} what happens?", "answer": "water",
                               "support": "A person pours water into a cup." if task == "sciq" else "",
                               "source_id": ident, "distractors": []}
                    elif task == "piqa":
                        row = {"ind": ident, "ctx": f"{ident} wash your hands", "endings": ["with soap", "with sand"],
                               "label": index % 2, "source_id": ident}
                    else:
                        row = {"ind": ident, "ctx": f"{ident} a person pours water into a cup.",
                               "endings": [" She drinks water.", " The cup is a car.", " Nothing happens.", " It is blue."],
                               "label": index % 4, "source_id": ident}
                    rows.append(row)
                hashes = {f"{name}.jsonl": write_split(directory, name, values) for name, values in splits.items()}
            (directory / "metadata.json").write_text(json.dumps({"sha256": hashes}))
        replay = root / "replay"
        replay.mkdir()
        (replay / "tokenizer.json").write_text(tokenizer.to_str())
        seq = tokenizer.encode("A person examines an object and then puts it away.").ids + [tokenizer.token_to_id("[EOS]")]
        torch.save([torch.tensor(seq, dtype=torch.int32)] * 2, replay / "train.pt")
        torch.save([torch.tensor(seq[::-1], dtype=torch.int32)] * 2, replay / "validation.pt")
        torch.manual_seed(4)
        model = LSTMLanguageModel(width=8, layers=1, vocab_size=tokenizer.get_vocab_size())
        init = root / "init.pt"
        torch.save({"model": model.state_dict(), "width": 8, "layers": 1,
                    "vocab_size": tokenizer.get_vocab_size(), "tokenizer_json": tokenizer.to_str()}, init)
        return sources, replay, init

    def test_matched_runs_and_exact_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sources, replay, init = self._fixture(root)
            # A short correct solution must not allow an overlong distractor
            # into the ranking batch. Filtering must also match the audit.
            directory = sources["piqa"]
            rows = [json.loads(line) for line in (directory / "train.jsonl").read_text().splitlines()]
            rows.append({"ind": "overlong", "ctx": "a unique long distractor example",
                         "endings": ["with soap", "water " * 200], "label": 0,
                         "source_id": "overlong"})
            metadata = json.loads((directory / "metadata.json").read_text())
            metadata["sha256"]["train.jsonl"] = write_split(directory, "train", rows)
            (directory / "metadata.json").write_text(json.dumps(metadata))
            def args(output, steps, supervised, resume=None):
                return SimpleNamespace(
                    init=init, replay_data=replay, nq_data=sources["nq"], commonsense_data=sources["commonsense"],
                    sciq_data=sources["sciq"], piqa_data=sources["piqa"], hellaswag_data=sources["hellaswag"],
                    output=root / output, steps=steps, batch_per_task=1, dev_examples=2, replay_batch_size=1,
                    seq_length=8, lr=.001, replay_weight=.25, max_question=32, max_support=64, max_answer=16,
                    piqa_context=32, piqa_target=32, hellaswag_context=32, hellaswag_target=32,
                    supervise_commonsense=supervised, commonsense_weight=.5, choice_score_scale=5.,
                    native_choice_format=True,
                    log_every=1, save_every=1, max_data_bytes=100000, seed=42, device="cpu", resume=resume)
            with contextlib.redirect_stdout(io.StringIO()):
                train(args("candidate", 2, True))
                train(args("control", 2, False))
                train(args("part", 1, True))
                train(args("resumed", 2, True, root / "part/latest.pt"))
            candidate = torch.load(root / "candidate/checkpoint.pt", weights_only=True)
            control = torch.load(root / "control/checkpoint.pt", weights_only=True)
            resumed = torch.load(root / "resumed/checkpoint.pt", weights_only=True)
            compare(candidate, control)
            metrics = json.loads((root / "candidate/metrics.json").read_text())
            self.assertEqual(metrics["filtered_overlong_targets"]["piqa"], 1)
            self.assertEqual(metrics["used_train_examples"]["piqa"], 2)
            for key in candidate["model"]:
                torch.testing.assert_close(candidate["model"][key], resumed["model"][key], rtol=0, atol=0)
            self.assertEqual(candidate["task_rng"], resumed["task_rng"])
            self.assertEqual(candidate["fineweb_rng"], resumed["fineweb_rng"])
            wrong = args("wrong", 2, True, root / "part/latest.pt")
            wrong.commonsense_weight = .7
            with self.assertRaisesRegex(ValueError, "configuration"):
                train(wrong)
            audit(SimpleNamespace(candidate=root / "candidate/checkpoint.pt", control=root / "control/checkpoint.pt",
                                  output=root / "audit.json"))
            self.assertEqual(json.loads((root / "audit.json").read_text())["status"], "passed")


if __name__ == "__main__":
    unittest.main()

