"""One recurrent adapter learns from text feedback and delivered spatial packets.

Replay retains raw delivered packets, not complete scenes or cached hidden states.
Source versions invalidate obsolete replay even after individual entries evict.
Feedback is explicit supervision; inference alone never steps the optimizer.
An optional phase gate keeps query control fixed while adapting packet processing.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from .online_facts import FactSession
from .spatial_observer import Observation, ObservationPort


def connector_fingerprint(bridge):
    result = hashlib.sha256()
    for key, value in sorted(bridge.connector_state().items()):
        result.update(key.encode())
        result.update(str((value.dtype, tuple(value.shape))).encode())
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


@dataclass(frozen=True)
class SpatialPrediction:
    question: str
    preview: torch.Tensor
    packet: Observation
    answer: str
    tokens: tuple[int, ...]
    returned_scalars: int


class SpatialFactSession(FactSession):
    """Text and spatial inference share the exact same session-local adapter."""
    def __init__(self, bridge, rank=32, lr=.005, steps=20, seed=42, replay_capacity=12, query_weight=0.,
                 adapt_query=True):
        if any(p.requires_grad for p in bridge.parameters()):
            raise ValueError('Freeze language core and spatial connectors before starting a session')
        super().__init__(bridge.core, 'recurrent', rank, lr, steps, seed, replay_capacity)
        self.bridge = bridge
        self.bridge_fingerprint = connector_fingerprint(bridge)
        self.source_versions = {}
        if query_weight < 0:
            raise ValueError('Nonnegative query retention weight required')
        if type(adapt_query) is not bool:
            raise ValueError('adapt_query must be a boolean')
        self.query_weight = query_weight
        self.adapt_query = adapt_query

    def control(self, preview, questions):
        """Optional phase gate protects the pretrained observation controller.

        The learned query still comes from the same core and preview. With the
        gate closed, online adaptation begins at packet processing, retaining
        the unadapted question state as the initial state for that phase.
        """
        return self.bridge.query(preview, questions, self.adapter if self.adapt_query else None)

    def invalidate_source(self, source_id, version):
        """A newer observation invalidates all older supervision for this source."""
        if not source_id or type(version) is not int or version < 1:
            raise ValueError('Source ID and positive integer version required')
        known = self.source_versions.get(source_id, 0)
        if version < known:
            raise ValueError('Stale spatial source version')
        removed = []
        if version > known:
            removed = [k for k, v in self.feedback.items()
                       if v.get('source_id') == source_id and v['version'] < version]
            for key in removed:
                del self.feedback[key]
            self.source_versions[source_id] = version
        return len(removed)

    @torch.no_grad()
    def observe(self, port: ObservationPort, question, max_tokens=8):
        """Read using the model query and generate; no answer label is accepted."""
        if not question.strip() or max_tokens < 1:
            raise ValueError('Nonempty question and positive generation limit required')
        if port.query_width != 6:
            raise ValueError('This connector requires a six-dimensional spatial query port')
        preview = port.preview().to(self.device)
        query, state = self.control(preview[None], [question])
        packet = port.observe(query[0])
        self.invalidate_source(packet.source_id, packet.version)
        answer, tokens = self.bridge.answer(packet.values.to(self.device)[None], packet.fine, state,
                                            max_tokens=max_tokens, recurrent_adapter=self.adapter)
        return SpatialPrediction(question, preview.detach().clone(), packet, answer, tuple(tokens),
                                 preview.numel() + packet.returned_scalars)

    def observe_packet_feedback(self, prediction, answer):
        """An external verifier delivers text supervision for a previous read.

        The verifier must check that the selected packet supports the answer;
        this API validates structure/version, not the truth of arbitrary text.
        """
        packet = prediction.packet
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError('Nonempty verified text answer required')
        expected_shape = (6, 4, 4) if packet.fine else (6,)
        if (packet.modality != 'spatial_signal' or prediction.preview.shape != (4, 4)
                or packet.values.shape != expected_shape or packet.query.shape != (6,)
                or not all(torch.isfinite(v).all() for v in (prediction.preview, packet.values, packet.query))):
            raise ValueError('Invalid delivered spatial packet/preview')
        if sorted(packet.query_region_map) != list(range(4)) or sorted(packet.query_precision_map) != [0, 1]:
            raise ValueError('Packet query maps must be permutations')
        selected = packet.query_region_map[int(packet.query[:4].argmax())]
        fine = bool(packet.query_precision_map[int(packet.query[4:].argmax())])
        y, x = selected // 2 * 4, selected % 2 * 4
        if (fine != packet.fine or packet.region != (y, x, y + 4, x + 4)
                or packet.returned_scalars != packet.values.numel()):
            raise ValueError('Packet provenance does not match its query')
        key = json.dumps(['spatial_signal', packet.source_id, prediction.question], ensure_ascii=False)
        previous = self.feedback.get(key)
        if previous is not None and packet.version <= previous['version']:
            raise ValueError('Feedback must supersede the resident spatial version')
        self.invalidate_source(packet.source_id, packet.version)
        example = {'modality': 'spatial_signal', 'question': prediction.question,
                   'preview': prediction.preview.to(self.device).detach().clone(),
                   'values': packet.values.to(self.device).detach().clone(), 'fine': packet.fine,
                   'answer': answer, 'source_id': packet.source_id, 'version': packet.version,
                   'query': packet.query.to(self.device).detach().clone(), 'region': packet.region,
                   'query_region_map': packet.query_region_map, 'query_precision_map': packet.query_precision_map}
        return self._learn_feedback(key, answer, packet.version, example)

    def example_loss(self, example):
        if example.get('modality') != 'spatial_signal':
            return super().example_loss(example)
        # Recompute the whole adapted trajectory at every update, keeping only
        # the observed preview and packet. Replay never reopens a source port.
        query, state = self.control(example['preview'][None], [example['question']])
        values = example['values'][None]
        encoded = (self.bridge.fine_encoder(values.flatten(1)) if example['fine']
                   else self.bridge.coarse_encoder(values))
        logits, targets = self.bridge.text_logits(encoded, state, [example['answer']], self.adapter)
        loss = nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten())
        if self.query_weight:
            # Retain the policy distribution that produced the verified read.
            # This is a stored action target, not an oracle region from a scene.
            target_query = example['query'][None]
            for part in (slice(0, 4), slice(4, 6)):
                loss = loss + self.query_weight * nn.functional.kl_div(
                    query[:, part].log_softmax(-1), target_query[:, part].softmax(-1), reduction='batchmean')
        return loss

    def checkpoint(self, core_sha256):
        checkpoint = super().checkpoint(core_sha256)
        checkpoint.update(task='spatial_fact_session', bridge_fingerprint=self.bridge_fingerprint,
                          source_versions=self.source_versions, query_weight=self.query_weight,
                          adapt_query=self.adapt_query)
        return checkpoint

    @classmethod
    def load(cls, bridge, path, core_sha256):
        checkpoint = torch.load(Path(path), map_location=bridge.core.embedding.weight.device, weights_only=True)
        if checkpoint.get('query_session') and cls is SpatialFactSession:
            raise ValueError('Query-adaptive checkpoint requires QueryAdaptiveSession.load')
        if (checkpoint.get('task') != 'spatial_fact_session' or checkpoint['core_sha256'] != core_sha256
                or checkpoint['tokenizer_json'] != bridge.core.text_tokenizer.to_str()
                or checkpoint['bridge_fingerprint'] != connector_fingerprint(bridge)):
            raise ValueError('Session/core/spatial-connector provenance differs')
        session = cls(bridge, rank=checkpoint['rank'], steps=checkpoint['steps'],
                      replay_capacity=checkpoint['replay_capacity'], query_weight=checkpoint.get('query_weight', 0.),
                      adapt_query=checkpoint.get('adapt_query', True))
        session.adapter.load_state_dict(checkpoint['adapter'])
        session.optimizer.load_state_dict(checkpoint['optimizer'])
        session.observed, session.feedback, session.updates = checkpoint['observed'], checkpoint['feedback'], checkpoint['updates']
        session.source_versions = checkpoint['source_versions']
        return session
