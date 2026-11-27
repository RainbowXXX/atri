"""Versioned text observations and explicit delivered-feedback parameter learning."""

from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

import torch

from .online_facts import FactSession
from .precision_observer import PrecisionTextSource, TextPacket, read_packets
from .window_observer import window_starts
from .qa import normalized
from .text_cache import CachedTextSource


@dataclass(frozen=True)
class VerifiedFeedback:
    """An external explicit annotation, released only with its observed answer span."""
    question: str
    answer: str
    start: int
    end: int


class VersionedTextSource(PrecisionTextSource):
    """Stable source addresses, latest-version index and append-only arrived event log.

    The working cache is bounded separately. Event history and version metadata
    grow with published sources; this is not bounded total memory.
    """
    def __init__(self, controller, tokenizer, coarse_limit=64, full_limit=256, region=None, stride=32):
        super().__init__(controller, tokenizer, coarse_limit, full_limit)
        if region is not None and not 0 < stride <= coarse_limit:
            raise ValueError('Require positive region stride <= window')
        self.region, self.stride = region, stride
        self.vector_width = controller.width + (region.width if region is not None else 0) + 1
        self._region_keys, self._starts = {}, {}
        self.document_index_tokens = self.region_index_tokens = 0
        self._events, self.identities, self._latest = [], {}, {}
        self.clock = 0

    @torch.no_grad()
    def publish(self, source_id, version, arrived_at, text, feedback=()):
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("Nonempty logical source ID required")
        if type(version) is not int or version < 1 or type(arrived_at) is not int or arrived_at < self.clock:
            raise ValueError("Positive version and causal nondecreasing arrival time required")
        previous = self._latest.get(source_id)
        if previous is not None and version <= previous["version"]:
            raise ValueError("A source version must increase, even after cache/replay eviction")
        feedback = tuple(feedback)
        if any(not isinstance(f, VerifiedFeedback) or not f.question.strip() or not f.answer.strip()
               or not 0 <= f.start < f.end <= len(text) or text[f.start:f.end] != f.answer for f in feedback):
            raise ValueError("Verified annotations must match exact answer spans in the published text")
        if len({f.question for f in feedback}) != len(feedback):
            raise ValueError("One annotation per question per source version required")
        encoding = self.tokenizer.encode(text)
        encoding.truncate(self.full_limit)
        if not encoding.ids:
            raise ValueError("Nonempty tokenized evidence required")
        features = torch.tensor(encoding.ids, device=next(self.controller.parameters()).device)
        key = self.controller.key(features).detach()
        if self.region is not None:
            starts = window_starts(len(encoding.ids), self.coarse_limit, self.stride)
            windows = [encoding.ids[start:start+self.coarse_limit] for start in starts]
            region_keys = self.region.vectors(windows, False).detach()
        if source_id not in self.identities:
            source = len(self.keys)
            self.identities[source_id] = source
            self.keys.append(key)
            self._texts.append(text)
            self._encodings.append(encoding)
        else:
            source = self.identities[source_id]
            self.keys[source], self._texts[source], self._encodings[source] = key, text, encoding
        event = {"source_id": source_id, "version": version, "arrived_at": arrived_at,
                 "text": text, "feedback": feedback}
        self._events.append(event)
        self._latest[source_id] = event
        self.document_index_tokens += len(encoding.ids)
        if self.region is not None:
            self._starts[source], self._region_keys[source] = starts, region_keys
            self.region_index_tokens += sum(map(len, windows))
        self.clock = arrived_at
        return source

    def packet_version(self, source):
        source_id = next(name for name, index in self.identities.items() if index == source)
        return self._latest[source_id]["version"]

    @property
    def event_count(self):
        return len(self._events)

    def metadata(self, source_id):
        event = self._latest[source_id]
        return {name: event[name] for name in ("source_id", "version", "arrived_at")}

    def append(self, text, features):
        raise ValueError("Versioned sources require publish with identity/version/arrival metadata")

    @torch.no_grad()
    def observe(self, vector, source=None):
        if self.region is None:
            packet = super().observe(vector, source)
        else:
            if vector.ndim != 1 or vector.numel() != self.vector_width or not vector.isfinite().all():
                raise ValueError('Expected document/region query plus precision coordinate')
            if not self.keys:
                return None
            scores = torch.stack(self.keys) @ vector[:self.controller.width]
            source = int(scores.argmax()) if source is None else source
            if type(source) is not int or not 0 <= source < len(self.keys):
                raise ValueError('Unknown source')
            start, stop = self.requested_range(vector, source)
            encoding = self._encodings[source]
            offsets = encoding.offsets[start:stop]
            left, right = min(a for a, _ in offsets), max(b for _, b in offsets)
            packet = TextPacket(source, self._texts[source][left:right], encoding.ids[start:stop],
                                [(a-left, b-left) for a, b in offsets], len(encoding.ids),
                                float(scores[source]), bool(vector[-1] > .5),
                                token_start=start, char_start=left)
            self.read_log.append({'source': source, 'fine': packet.fine, 'tokens': len(packet.tokens),
                                  'start': start, 'stop': stop})
        if packet is None:
            return None
        source_id = next(name for name, index in self.identities.items() if index == packet.source)
        event = self._latest[source_id]
        feedback = tuple(f for f in event["feedback"]
                         if packet.char_start <= f.start and f.end <= packet.char_start + len(packet.text))
        self.read_log[-1].update(source_id=source_id, version=event["version"], arrived_at=event["arrived_at"])
        return replace(packet, source_id=source_id, version=event["version"], arrived_at=event["arrived_at"], feedback=feedback)

    def requested_range(self, vector, source):
        length = len(self._encodings[source].ids)
        start = 0
        if self.region is not None and vector[-1] <= .5:
            selected = int((self._region_keys[source] @ vector[self.controller.width:-1]).argmax())
            start = self._starts[source][selected]
        return start, length if vector[-1] > .5 else min(length, start + self.coarse_limit)


class VersionedFactPipeline:
    """Query-driven observations plus a session adapter; generation never reads labels.

    Exact-question provenance gates stale adapters until refreshed. It does not
    erase old information from parameters or protect arbitrary paraphrases.
    """
    def __init__(self, query, tokenizer, query_checkpoint, reader, reader_checkpoint, eviction,
                 session, core_sha256, capacity=8, strategy="learned", coarse_limit=64, detail_policy=None,
                 detail_checkpoint=None, refresh_forgotten=False, region=None, stride=32, scope=None):
        if query_checkpoint["hashes"]["core"] != reader_checkpoint["hashes"]["core"]:
            raise ValueError("Query/reader core provenance differs")
        if core_sha256 != query_checkpoint["hashes"]["core"] or session.observed or session.feedback:
            raise ValueError("Matching core provenance and fresh fact session required")
        if tokenizer.to_str() != reader_checkpoint["tokenizer_json"] or tokenizer.to_str() != session.tokenizer.to_str():
            raise ValueError("Query/reader/session tokenizers differ")
        for name in ("max_question", "max_support"):
            if query_checkpoint["limits"][name] != reader_checkpoint["limits"][name]:
                raise ValueError("Query/reader limits differ")
        if (detail_policy is None) != (detail_checkpoint is None):
            raise ValueError("Precision policy and checkpoint must be supplied together")
        if detail_checkpoint is not None:
            metadata = detail_checkpoint["metadata"]
            if (metadata["core_sha256"] != core_sha256 or metadata["limits"] != reader_checkpoint["limits"]
                    or detail_checkpoint["query_width"] != query.width + (region.width if region is not None else 0)):
                raise ValueError("Precision/core/reader metadata differs")
        self.query, self.tokenizer, self.reader = query.eval(), tokenizer, reader.eval()
        self.limits, self.threshold = reader_checkpoint["limits"], reader_checkpoint["threshold"]
        self.region = region
        self.scope = scope
        if scope is not None and scope.tokenizer.to_str() != tokenizer.to_str():
            raise ValueError('Scope/session tokenizers differ')
        self.archive = VersionedTextSource(query, tokenizer, coarse_limit, self.limits["max_support"], region, stride)
        self.source = CachedTextSource(self.archive, eviction, capacity, strategy)
        self.session, self.provenance = session, {}
        self.refresh_forgotten = refresh_forgotten
        self.detail_policy, self.detail_checkpoint = detail_policy, detail_checkpoint
        if detail_policy is not None:
            detail_policy.eval().requires_grad_(False)
        self.device = next(query.parameters()).device

    def publish(self, source_id, version, arrived_at, text, feedback=()):
        source = self.archive.publish(source_id, version, arrived_at, text, feedback)
        self.source.invalidate(source)
        # Retire stale replay even if no new answer has been observed. Parameter
        # removal is not claimed: generate() refuses known stale exact questions.
        for question, provenance in self.provenance.items():
            if provenance["source_id"] == source_id:
                self.session.feedback.pop(question, None)
        return source

    def generate(self, question, variant="exact"):
        resolution = self.resolve_question(question)
        if resolution['kind'] == 'ambiguous':
            return {'status': 'ambiguous_provenance', 'answer': '', 'scope': resolution}
        known = self.provenance.get(resolution['question'])
        diagnostic = {'scope': resolution} if self.scope is not None else {}
        if known is None:
            return {"status": "unobserved", "answer": self.session.generate(question, variant, use_adapter=False), **diagnostic}
        latest = self.archive.metadata(known["source_id"])["version"]
        if latest != known["version"]:
            return {"status": "needs_observation", "answer": "", "source_id": known["source_id"], "version": latest, **diagnostic}
        return {"status": "current", "answer": self.session.generate(question, variant), **known, **diagnostic}

    def resolve_question(self, question):
        if self.scope is not None:
            return self.scope.resolve(question, self.provenance)
        return {'kind': 'exact' if question in self.provenance else 'unobserved',
                'question': question if question in self.provenance else None}

    def observe_and_learn(self, question, fine=True):
        # Also guard lower-level source publication before any later gradient.
        for previous_question, known in self.provenance.items():
            if self.archive.metadata(known["source_id"])["version"] != known["version"]:
                self.session.feedback.pop(previous_question, None)
        tokens = self.tokenizer.encode(question).ids[:self.limits["max_question"]]
        if not tokens:
            raise ValueError("Nonempty question required")
        with torch.no_grad():
            vector = self.query.query(tokens)
            if self.region is not None:
                vector = torch.cat((vector, self.region.query(tokens)))
            resolution = self.resolve_question(question)
            feedback_question = resolution['question'] or question
            known = self.provenance.get(resolution['question'])
            stale = known is not None and self.archive.metadata(known["source_id"])["version"] != known["version"]
            # Source provenance enables an explicit recheck; it is not an answer lookup.
            source_hint = self.archive.identities[known["source_id"]] if stale else None
            packet = self.source.observe(torch.cat((vector, vector.new_tensor([0. if self.detail_policy is not None else float(fine)]))), source_hint)
            if packet is None:
                return {**self.generate(question), "observations": 0, "updates": 0, "reader_evidence_tokens": 0}
            result = read_packets(self.reader, [question], [packet], self.tokenizer, self.limits, self.threshold, self.device, 1)[0]
            cost, upgrade = len(packet.tokens), False
            if self.detail_policy is not None:
                score = self.detail_policy(vector[None], torch.tensor([result["statistics"]], device=self.device)).item()
                upgrade = len(packet.tokens) < packet.full_length and score > self.detail_checkpoint["threshold"]
                if upgrade:
                    packet = self.source.observe(torch.cat((vector, vector.new_ones(1))), packet.source)
                    cost += len(packet.tokens)
                    result = read_packets(self.reader, [question], [packet], self.tokenizer, self.limits, self.threshold, self.device, 1)[0]
        updates, refreshed = 0, False
        # Prefer explicit supervision for the actual question; do not let an
        # approximate scope match redirect that feedback to a different key.
        if any(annotation.question == question for annotation in packet.feedback):
            feedback_question = question
        for annotation in packet.feedback:
            if annotation.question != feedback_question:
                continue
            previous = self.provenance.get(feedback_question)
            if previous is not None:
                if previous["source_id"] != packet.source_id:
                    raise ValueError("Cross-source authority conflicts require an explicit resolution policy")
                if previous["version"] == packet.version:
                    # Only a newly delivered explicit annotation can diagnose
                    # forgotten parameters. This is not a lookup during generation.
                    if (not self.refresh_forgotten or feedback_question in self.session.feedback
                            or normalized(self.session.generate(feedback_question)) == normalized(annotation.answer)):
                        continue
                    refreshed = True
            update = self.session.observe_feedback(feedback_question, annotation.answer, packet.version)
            updates += update["updates"]
            self.provenance[feedback_question] = {"source_id": packet.source_id, "version": packet.version}
        return {**self.generate(question), "observed_source_id": packet.source_id, "observed_version": packet.version,
                "observations": 1 + int(upgrade), "upgrade": upgrade, "reader_answer": result["answer"],
                "reader_evidence_tokens": cost, "updates": updates, "verified_feedback_delivered": len(packet.feedback),
                "recheck": stale, "refreshed_forgotten": refreshed}

    def save(self, directory, core_sha256, component_hashes):
        directory = Path(directory)
        if directory.exists():
            raise ValueError("New pipeline checkpoint directory required")
        directory.mkdir(parents=True)
        self.session.save(directory / "facts.pt", core_sha256)
        events = [{**event, "feedback": [asdict(f) for f in event["feedback"]]} for event in self.archive._events]
        state = {"task": "versioned_fact_pipeline", "core_sha256": core_sha256,
                 "component_hashes": component_hashes, "events": events, "provenance": self.provenance,
                 "capacity": self.source.slots.ids.size(1), "strategy": self.source.strategy,
                 "coarse_limit": self.archive.coarse_limit, "refresh_forgotten": self.refresh_forgotten,
                 "region_width": self.region.width if self.region is not None else None,
                 "stride": self.archive.stride if self.region is not None else None,
                 'scope': self.scope.config if self.scope is not None else None}
        (directory / "state.json").write_text(json.dumps(state, indent=2) + "\n")

    def restore(self, directory, core_sha256, component_hashes):
        if self.archive.event_count or self.provenance or self.source.read_log:
            raise ValueError("Restore requires a fresh pipeline")
        directory = Path(directory)
        state = json.loads((directory / "state.json").read_text())
        if (state["task"] != "versioned_fact_pipeline" or state["core_sha256"] != core_sha256
                or state["component_hashes"] != component_hashes or state["capacity"] != self.source.slots.ids.size(1)
                or state["strategy"] != self.source.strategy or state["coarse_limit"] != self.archive.coarse_limit
                or state.get("refresh_forgotten", False) != self.refresh_forgotten):
            raise ValueError("Pipeline/component provenance or cache configuration differs")
        if (state.get('region_width') != (self.region.width if self.region is not None else None)
                or state.get('stride') != (self.archive.stride if self.region is not None else None)):
            raise ValueError('Restored region configuration differs')
        if state.get('scope') != (self.scope.config if self.scope is not None else None):
            raise ValueError('Restored provenance scope differs')
        for event in state["events"]:
            self.archive.publish(event["source_id"], event["version"], event["arrived_at"], event["text"],
                                 tuple(VerifiedFeedback(**f) for f in event["feedback"]))
        restored_session = FactSession.load(self.session.core, directory / "facts.pt", core_sha256)
        def consolidation_config(session):
            c = session.consolidation
            return (c.weight, c.decay, c.epsilon) if c is not None else None
        if consolidation_config(restored_session) != consolidation_config(self.session):
            raise ValueError("Restored consolidation configuration differs")
        self.session = restored_session
        self.provenance = state["provenance"]
        for question, known in self.provenance.items():
            if known["source_id"] not in self.archive.identities or known["version"] > self.archive.metadata(known["source_id"])["version"]:
                raise ValueError("Invalid restored fact/source provenance")
            if known["version"] != self.archive.metadata(known["source_id"])["version"]:
                self.session.feedback.pop(question, None)
        # Payload cache and eviction recurrence deliberately restart cold. Learned
        # adapter/optimizer, source versions and stale gates are preserved.
