"""Session-local parameter learning from delivered QA feedback, with causal correction probes."""

import argparse
import json
from pathlib import Path
import random

import torch
from torch import nn

from .generate import load_core
from .consolidation import SynapticConsolidation
from .observer_language import SessionAdapter
from .qa import normalized, read_split
from .semantic_observer import device_for
from .train_semantics import digest


class HiddenAdapter(nn.Module):
    """Learn a low-rank residual over frozen LSTM states, with a frozen shared head."""
    def __init__(self, width, rank=32):
        super().__init__()
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden):
        return hidden.detach() + self.up(torch.tanh(self.down(hidden.detach())))


class RecurrentInputAdapter(HiddenAdapter):
    """Same low-rank parameters, applied before the final LSTM, retaining gradients."""
    def forward(self, hidden):
        return hidden + self.up(torch.tanh(self.down(hidden)))


class FactSession:
    """No answer labels enter score/generate; observe_feedback is the only update API."""
    def __init__(self, core, kind="hidden", rank=32, lr=.005, steps=20, seed=42, replay_capacity=0,
                 anchor_weight=0.0, anchors=None, anchor_batch=4,
                 consolidation_weight=0.0, consolidation_decay=.95, consolidation_epsilon=.001):
        if core.text_tokenizer is None or min(rank, lr, steps) <= 0:
            raise ValueError("BPE core and positive rank/lr/steps required")
        if kind not in ("hidden", "logits", "frozen", "recurrent"):
            raise ValueError("Unknown adapter kind")
        if any(parameter.requires_grad for parameter in core.parameters()):
            raise ValueError("Shared core must be frozen before creating a session")
        self.core, self.tokenizer, self.kind, self.rank = core, core.text_tokenizer, kind, rank
        self.device = core.embedding.weight.device
        self.steps, self.observed, self.updates = steps, [], 0
        if replay_capacity < 0:
            raise ValueError("Nonnegative replay capacity required")
        self.replay_capacity, self.feedback = replay_capacity, {}
        if anchor_weight < 0 or anchor_batch < 1 or (anchor_weight and not anchors):
            raise ValueError("Nonnegative weight, positive batch and anchors for positive weight required")
        self.anchor_weight, self.anchors, self.anchor_batch = anchor_weight, anchors or [], anchor_batch
        if kind == 'recurrent' and anchor_weight and any('inputs' not in a or 'start' not in a for a in self.anchors):
            raise ValueError('Recurrent adaptation requires token trajectories for anchors; cached-state anchors are unsupported')
        with torch.random.fork_rng(devices=[self.device.index] if self.device.type == "cuda" else []):
            torch.manual_seed(seed)
            self.adapter = (SessionAdapter(rank, core.embedding.num_embeddings) if kind == "logits"
                            else (RecurrentInputAdapter if kind == 'recurrent' else HiddenAdapter)(
                                core.embedding.embedding_dim, rank)).to(self.device)
        self.optimizer = torch.optim.AdamW(self.adapter.parameters(), lr=lr)
        if consolidation_weight < 0 or (kind == "frozen" and consolidation_weight):
            raise ValueError("Nonnegative consolidation weight and trainable adapter required")
        self.consolidation = (SynapticConsolidation(self.adapter, consolidation_weight,
                                                   consolidation_decay, consolidation_epsilon)
                              if consolidation_weight else None)

    def prefix(self, question, variant="exact"):
        if variant == "exact":
            text = "Question: " + question + "\nAnswer:"
        elif variant == "wrapped":
            text = "Please answer this question: " + question + "\nAnswer:"
        else:
            raise ValueError("Unknown prompt variant")
        tokens = self.tokenizer.encode(text).ids
        if not tokens:
            raise ValueError("Nonempty question required")
        return tokens

    def sequence(self, question, answer, variant="exact"):
        prefix = self.prefix(question, variant)
        suffix = self.tokenizer.encode(" " + answer).ids
        eos = self.tokenizer.token_to_id("[EOS]")
        if not suffix or eos is None:
            raise ValueError("Nonempty answer and EOS required")
        suffix += [eos]
        inputs = torch.tensor([(prefix + suffix)[:-1]], device=self.device)
        return inputs, len(prefix) - 1, torch.tensor([suffix], device=self.device)

    def hidden_advance(self, inputs, state=None, use_adapter=True):
        if self.kind == 'recurrent' and use_adapter:
            return self.core.hidden_advance(inputs, state, recurrent_adapter=self.adapter)
        return self.core.hidden_advance(inputs, state)

    @torch.no_grad()
    def encoded(self, question, answer, variant="exact", use_adapter=True):
        inputs, start, target = self.sequence(question, answer, variant)
        hidden = self.hidden_advance(inputs, use_adapter=use_adapter)[0].detach()
        # The first selected state precedes the first answer token.
        return hidden[:, start:], target

    def example_logits(self, example):
        if self.kind == 'recurrent':
            hidden = self.hidden_advance(example['inputs'])[0][:, example['start']:]
        else:
            hidden = example['hidden']
        return self.logits(hidden)

    def example_loss(self, example):
        return nn.functional.cross_entropy(self.example_logits(example).flatten(0, 1), example['target'].flatten())

    def anchor_loss(self, value):
        if 'inputs' in value:
            hidden = self.hidden_advance(value['inputs'])[0][:, value['start']:]
        else:
            hidden = value['hidden']
        logits = self.logits(hidden)
        return nn.functional.kl_div(logits.log_softmax(-1), value['probabilities'],
                                    reduction='sum') / hidden.shape[1]

    def logits(self, hidden, use_adapter=True):
        if not use_adapter:
            return self.core.head(hidden.detach())
        if self.kind == "hidden":
            return self.core.head(self.adapter(hidden))
        if self.kind == 'recurrent':
            return self.core.head(hidden)
        base = self.core.head(hidden.detach())
        return self.adapter(base) if self.kind == "logits" else base

    @torch.no_grad()
    def score(self, question, candidates, variant="exact", use_adapter=True):
        values = []
        for answer in candidates:
            hidden, target = self.encoded(question, answer, variant, use_adapter)
            values.append(-nn.functional.cross_entropy(self.logits(hidden, use_adapter).flatten(0, 1), target.flatten()).item())
        return values

    @torch.no_grad()
    def generate(self, question, variant="exact", max_tokens=24, use_adapter=True):
        inputs = torch.tensor([self.prefix(question, variant)], device=self.device)
        hidden, state = self.hidden_advance(inputs, use_adapter=use_adapter)
        output = []
        for _ in range(max_tokens):
            token = self.logits(hidden[:, -1:], use_adapter).argmax(-1).item()
            if token == self.tokenizer.token_to_id("[EOS]"):
                break
            output.append(token)
            hidden, state = self.hidden_advance(torch.tensor([[token]], device=self.device), state, use_adapter)
        return self.tokenizer.decode(output)

    def observe_feedback(self, question, answer, version=None):
        """Feedback is explicitly delivered before any label is used for gradients."""
        version = len(self.observed) + 1 if version is None else version
        if not isinstance(version, int) or version < 1:
            raise ValueError("Positive integer feedback version required")
        previous = self.feedback.get(question)
        if previous is not None and version <= previous["version"]:
            raise ValueError("Feedback must supersede the resident version")
        if self.kind == 'recurrent':
            inputs, start, target = self.sequence(question, answer)
            example = {'inputs': inputs, 'start': start, 'target': target}
        else:
            hidden, target = self.encoded(question, answer)
            example = {'hidden': hidden, 'target': target}
        return self._learn_feedback(question, answer, version, example)

    def _learn_feedback(self, question, answer, version, example):
        """Shared update loop; subclasses can replay delivered non-text packets."""
        self.observed.append({"question": question, "answer": answer, "version": version})
        if self.replay_capacity:
            # Same question's older supervision is replaced, never replayed against its correction.
            self.feedback.pop(question, None)
            self.feedback[question] = {**example, "version": version}
            while len(self.feedback) > self.replay_capacity:
                self.feedback.pop(next(iter(self.feedback)))
        if self.kind == "frozen":
            return {"updates": 0}
        if self.consolidation is not None:
            self.consolidation.begin()
        before = None
        for _ in range(self.steps):
            self.optimizer.zero_grad(set_to_none=True)
            current_loss = self.example_loss(example)
            replay = [value for key, value in self.feedback.items() if key != question]
            loss = (current_loss + sum(self.example_loss(value) for value in replay)) / (1 + len(replay))
            if self.anchor_weight:
                # Only frozen-core predictions from independently selected training
                # questions; neither feedback nor evaluation targets supply anchors.
                selected = [self.anchors[(self.updates * self.anchor_batch + i) % len(self.anchors)]
                            for i in range(self.anchor_batch)]
                anchor_loss = sum(self.anchor_loss(value) for value in selected) / len(selected)
                loss = loss + self.anchor_weight * anchor_loss
            before = current_loss.item() if before is None else before
            gradients = self.consolidation.gradients(loss) if self.consolidation is not None else None
            if self.consolidation is not None:
                loss = loss + self.consolidation.penalty()
            loss.backward()
            nn.utils.clip_grad_norm_(self.adapter.parameters(), 1.)
            parameter_before = self.consolidation.before_step() if self.consolidation is not None else None
            self.optimizer.step()
            if self.consolidation is not None:
                self.consolidation.after_step(parameter_before, gradients)
            self.updates += 1
        with torch.no_grad():
            after = self.example_loss(example).item()
        if self.consolidation is not None:
            self.consolidation.finish()
        return {"updates": self.steps, "feedback_loss_before": before, "feedback_loss_after": after,
                "replayed_resident_facts": len(replay)}

    def save(self, path, core_sha256):
        path = Path(path)
        if path.exists():
            raise ValueError("Session checkpoint already exists")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.checkpoint(core_sha256), path)

    def checkpoint(self, core_sha256):
        return {"task": "online_fact_session", "adapter": self.adapter.state_dict(),
                    "optimizer": self.optimizer.state_dict(), "kind": self.kind, "rank": self.rank,
                    "steps": self.steps, "updates": self.updates, "observed": self.observed,
                    "feedback": self.feedback, "replay_capacity": self.replay_capacity,
                    "anchor_weight": self.anchor_weight, "anchors": self.anchors,
                    "anchor_batch": self.anchor_batch,
                    "consolidation": self.consolidation.state_dict() if self.consolidation is not None else None,
                    "core_sha256": core_sha256, "tokenizer_json": self.tokenizer.to_str()}

    @classmethod
    def load(cls, core, path, core_sha256):
        checkpoint = torch.load(path, map_location=core.embedding.weight.device, weights_only=True)
        if (checkpoint.get("task") != "online_fact_session" or checkpoint["core_sha256"] != core_sha256
                or checkpoint["tokenizer_json"] != core.text_tokenizer.to_str()):
            raise ValueError("Session/core provenance differs")
        consolidation = checkpoint.get("consolidation")
        session = cls(core, checkpoint["kind"], checkpoint["rank"], steps=checkpoint["steps"],
                      replay_capacity=checkpoint["replay_capacity"], anchor_weight=checkpoint.get("anchor_weight", 0.0),
                      anchors=checkpoint.get("anchors"), anchor_batch=checkpoint.get("anchor_batch", 4),
                      consolidation_weight=consolidation["weight"] if consolidation else 0.,
                      consolidation_decay=consolidation["decay"] if consolidation else .95,
                      consolidation_epsilon=consolidation["epsilon"] if consolidation else .001)
        session.adapter.load_state_dict(checkpoint["adapter"])
        session.optimizer.load_state_dict(checkpoint["optimizer"])
        if consolidation is not None:
            session.consolidation.load_state_dict(consolidation)
        session.observed, session.feedback, session.updates = checkpoint["observed"], checkpoint["feedback"], checkpoint["updates"]
        return session


@torch.no_grad()
def prediction_anchors(core, questions, max_tokens=24, token_trajectories=False):
    """Distillation targets from frozen greedy trajectories; no reference answers."""
    if max_tokens < 1:
        raise ValueError("Positive anchor trajectory length required")
    helper = FactSession(core, "frozen")
    anchors = []
    for question in questions:
        for variant in ("exact", "wrapped"):
            tokens = torch.tensor([helper.prefix(question, variant)], device=helper.device)
            hidden, state = core.hidden_advance(tokens)
            prefix_length = tokens.shape[1]
            trajectory = [tokens]
            states, probabilities = [], []
            for _ in range(max_tokens):
                current = hidden[:, -1:]
                logits = core.head(current)
                states.append(current.detach())
                probabilities.append(logits.softmax(-1))
                token = logits.argmax(-1).item()
                if token == helper.tokenizer.token_to_id("[EOS]"):
                    break
                next_token = torch.tensor([[token]], device=helper.device)
                hidden, state = core.hidden_advance(next_token, state)
                trajectory.append(next_token)
            # One input position precedes each target distribution, including EOS.
            anchor = ({'inputs': torch.cat(trajectory, dim=1)[:, :prefix_length + len(states) - 1],
                       'start': prefix_length - 1} if token_trajectories
                      else {'hidden': torch.cat(states, dim=1)})
            anchors.append({**anchor, "probabilities": torch.cat(probabilities, dim=1)})
    return anchors


def probes(session, rows, targets):
    records = []
    for row, target in zip(rows, targets, strict=True):
        candidates = [row["answer"], *row["distractors"]]
        for variant in ("exact", "wrapped"):
            scores = session.score(row["question"], candidates, variant)
            generated = session.generate(row["question"], variant)
            prediction = candidates[max(range(len(scores)), key=scores.__getitem__)]
            records.append({"id": row["id"], "variant": variant, "target": target,
                            "candidate_prediction": prediction, "candidate_scores": scores,
                            "candidate_correct": normalized(prediction) == normalized(target),
                            "generation": generated, "generation_correct": normalized(generated) == normalized(target)})
    return records


def evaluate(args):
    device = device_for(args.device)
    torch.set_num_threads(2)
    core = load_core(args.core, device).requires_grad_(False)
    before = {name: value.detach().cpu().clone() for name, value in core.state_dict().items()}
    rows = read_split(args.data, args.split)
    rng = random.Random(args.seed)
    chosen = rng.sample(rows, args.episodes * (args.facts + 2))
    anchor_rows, anchors = [], []
    if args.anchor_weight:
        excluded_questions = {normalized(r["question"]) for r in chosen}
        excluded_sources = {r["source_id"] for r in chosen}
        eligible = [r for r in read_split(args.data, "train")
                    if normalized(r["question"]) not in excluded_questions and r["source_id"] not in excluded_sources]
        anchor_rows = random.Random(args.anchor_seed).sample(eligible, args.anchor_questions)
        anchors = prediction_anchors(core, [r["question"] for r in anchor_rows], args.anchor_tokens)
    records = []
    for episode in range(args.episodes):
        block = chosen[episode * (args.facts + 2):(episode + 1) * (args.facts + 2)]
        facts, unobserved = block[:args.facts], block[args.facts:]
        for kind in args.adapters.split(","):
            session = FactSession(core, "hidden" if kind == "hidden_replay" else kind, args.rank, args.lr,
                                  args.steps, args.adapter_seed + episode,
                                  args.replay_capacity if kind == "hidden_replay" else 0,
                                  args.anchor_weight, anchors, args.anchor_batch)
            baseline = probes(session, facts, [row["answer"] for row in facts])
            stages = [{"stage": "before_feedback", "probes": baseline}]
            stages.append({"stage": "unobserved_before", "probes": probes(session, unobserved, [r["answer"] for r in unobserved])})
            for i, row in enumerate(facts):
                update = session.observe_feedback(row["question"], row["answer"])
                stages.append({"stage": "acquire", "fact_index": i, "feedback": dict(session.observed[-1]),
                               "update": update, "probes": probes(session, facts[:i + 1], [r["answer"] for r in facts[:i + 1]])})
            # Controlled conflicting feedback, not a claim that the new answer is true.
            changed = facts[0]["distractors"][0]
            update = session.observe_feedback(facts[0]["question"], changed)
            stages.append({"stage": "counterfactual_correction", "fact_index": 0,
                           "feedback": dict(session.observed[-1]), "update": update,
                           "probes": probes(session, facts, [changed, *[r["answer"] for r in facts[1:]]])})
            stages.append({"stage": "unobserved_after", "probes": probes(session, unobserved, [r["answer"] for r in unobserved])})
            records.append({"episode": episode, "adapter": kind, "stages": stages, "total_updates": session.updates})
            if args.sessions_output:
                session.save(args.sessions_output / f"episode-{episode}-{kind}.pt", digest(args.core))
            print(json.dumps({"episode": episode, "adapter": kind, "updates": session.updates}), flush=True)
    measurements = {}
    for kind in args.adapters.split(","):
        matching = [row for row in records if row["adapter"] == kind]
        measurements[kind] = {}
        for variant in ("exact", "wrapped"):
            groups = {"before_feedback": [], "latest_acquisition": [], "retained_after_acquisition": [],
                      "corrected_fact": [], "retained_after_correction": [], "unobserved_before": [], "unobserved_after": []}
            for record in matching:
                for stage in record["stages"]:
                    selected = [p for p in stage["probes"] if p["variant"] == variant]
                    if stage["stage"] == "before_feedback":
                        groups["before_feedback"].extend(selected)
                    elif stage["stage"] == "acquire":
                        groups["latest_acquisition"].append(selected[-1])
                        if stage["fact_index"] == args.facts - 1:
                            groups["retained_after_acquisition"].extend(selected[:-1])
                    elif stage["stage"] == "counterfactual_correction":
                        groups["corrected_fact"].append(selected[0])
                        groups["retained_after_correction"].extend(selected[1:])
                    else:
                        groups[stage["stage"]].extend(selected)
            measurements[kind][variant] = {name: {"examples": len(values),
                "candidate_accuracy": sum(p["candidate_correct"] for p in values) / len(values),
                "generation_exact_match": sum(p["generation_correct"] for p in values) / len(values)}
                for name, values in groups.items()}
    unchanged = all(torch.equal(value.detach().cpu(), before[name]) for name, value in core.state_dict().items())
    if not unchanged:
        raise AssertionError("Shared language core changed")
    report = {"measurements": measurements, "records": records, "shared_parameters_unchanged": unchanged,
              "core_sha256": digest(args.core), "validation_sha256": digest(args.data / "validation.jsonl"),
              "evaluation_sha256": digest(args.data / f"{args.split}.jsonl"),
              "anchor_train_sha256": digest(args.data / "train.jsonl") if anchors else None,
              "anchor_question_ids": [r["id"] for r in anchor_rows],
              "anchor_source_ids": [r["source_id"] for r in anchor_rows],
              "anchor_trajectories": len(anchors),
              "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
              "limitation": "Explicit supervised QA feedback; synthetic conflicting distractor correction; wrapped prompts are not independent semantic paraphrases; no retrieval or context evidence at probes; exploratory validation, not commonsense proof."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(measurements), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sessions-output", type=Path)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--facts", type=int, default=4)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--lr", type=float, default=.005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--adapter-seed", type=int, default=42)
    parser.add_argument("--adapters", default="frozen,logits,hidden")
    parser.add_argument("--replay-capacity", type=int, default=8)
    parser.add_argument("--split", choices=("development", "validation"), default="validation")
    parser.add_argument("--anchor-weight", type=float, default=0.0)
    parser.add_argument("--anchor-questions", type=int, default=64)
    parser.add_argument("--anchor-batch", type=int, default=4)
    parser.add_argument("--anchor-tokens", type=int, default=24)
    parser.add_argument("--anchor-seed", type=int, default=1001)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if min(args.episodes, args.steps, args.rank, args.lr) <= 0 or args.facts < 2:
        parser.error("Positive episodes/steps/rank/lr and at least 2 facts required")
    if args.replay_capacity < 1 or any(kind not in ("frozen", "logits", "hidden", "hidden_replay") for kind in args.adapters.split(",")):
        parser.error("Positive replay capacity and known adapter kinds required")
    if args.anchor_weight < 0 or min(args.anchor_questions, args.anchor_batch, args.anchor_tokens) < 1:
        parser.error("Nonnegative anchor weight and positive anchor sizes required")
    evaluate(args)


if __name__ == "__main__":
    main()
