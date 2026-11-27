"""Separate online policy parameters from content adaptation on a shared core.

The query connector learns an endpoint's action convention from explicit action
feedback. It does not learn where/what to observe without such supervision.
"""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .spatial_facts import SpatialFactSession


class QueryAdaptiveSession(SpatialFactSession):
    def __init__(self, bridge, query_lr=.02, query_capacity=64, **kwargs):
        if query_lr <= 0 or query_capacity < 1:
            raise ValueError('Positive query learning rate/capacity required')
        kwargs['adapt_query'] = False
        super().__init__(bridge, **kwargs)
        self.query_adapter = nn.Linear(6, 6).to(self.device)
        nn.init.zeros_(self.query_adapter.weight)
        nn.init.zeros_(self.query_adapter.bias)
        self.query_optimizer = torch.optim.AdamW(self.query_adapter.parameters(), lr=query_lr)
        self.query_capacity = query_capacity
        self.query_feedback = {}
        self.query_version, self.query_updates = 0, 0

    def control(self, preview, questions):
        query, state = self.bridge.query(preview, questions)
        # Content gradients never cross the policy connector or question state.
        return query + self.query_adapter(query.detach()), state

    def observe_query_feedback(self, preview, questions, region_slots, precision_slots, version, steps=100):
        """Explicit action targets delivered by an external calibration teacher.

        A new convention version invalidates ALL earlier policy targets. The
        capacity counts calibration requests, with FIFO eviction. Text/packet
        feedback never invokes this optimizer. No action labels enter control.
        """
        if type(version) is not int or version < 1 or version < self.query_version or steps < 1:
            raise ValueError('Positive nonstale query version and steps required')
        count = len(questions)
        if preview.shape != (count, 4, 4) or not torch.isfinite(preview).all() or not count:
            raise ValueError('Finite identifier preview for each question required')
        if any(not isinstance(q, str) or not q.strip() for q in questions):
            raise ValueError('Nonempty calibration questions required')
        regions = torch.as_tensor(region_slots, device=self.device)
        precisions = torch.as_tensor(precision_slots, device=self.device)
        if (regions.shape != (count,) or precisions.shape != (count,)
                or regions.dtype != torch.long or precisions.dtype != torch.long
                or not ((regions >= 0) & (regions < 4)).all()
                or not ((precisions >= 0) & (precisions < 2)).all()):
            raise ValueError('Integer action slots in range required')
        if version > self.query_version:
            self.query_feedback.clear()
            self.query_version = version
        for i, question in enumerate(questions):
            # Key includes actual observed identifiers, not just repeated template.
            key = repr((question, preview[i].detach().cpu().flatten().tolist()))
            self.query_feedback.pop(key, None)
            self.query_feedback[key] = {'question': question, 'preview': preview[i].to(self.device).detach().clone(),
                                        'region': int(regions[i]), 'precision': int(precisions[i]), 'version': version}
            while len(self.query_feedback) > self.query_capacity:
                self.query_feedback.pop(next(iter(self.query_feedback)))
        rows = list(self.query_feedback.values())
        with torch.no_grad():
            base, _ = self.bridge.query(torch.stack([r['preview'] for r in rows]), [r['question'] for r in rows])
        region = torch.tensor([r['region'] for r in rows], device=self.device)
        precision = torch.tensor([r['precision'] for r in rows], device=self.device)
        def loss():
            logits = base + self.query_adapter(base)
            return F.cross_entropy(logits[:, :4], region) + F.cross_entropy(logits[:, 4:], precision)
        before = float(loss().detach())
        for _ in range(steps):
            self.query_optimizer.zero_grad(set_to_none=True)
            value = loss()
            if not torch.isfinite(value):
                raise ValueError('Nonfinite query loss')
            value.backward()
            nn.utils.clip_grad_norm_(self.query_adapter.parameters(), 1.)
            self.query_optimizer.step()
            self.query_updates += 1
        return {'query_steps': steps, 'loss_before': before, 'loss_after': float(loss().detach()),
                'resident_requests': len(rows), 'version': version}

    def checkpoint(self, core_sha256):
        result = super().checkpoint(core_sha256)
        # Base session loader checks provenance and constructs this subclass.
        result.update(query_adapter=self.query_adapter.state_dict(),
                      query_optimizer=self.query_optimizer.state_dict(), query_capacity=self.query_capacity,
                      query_feedback=self.query_feedback, query_version=self.query_version,
                      query_updates=self.query_updates, query_session=True)
        return result

    @classmethod
    def load(cls, bridge, path, core_sha256):
        checkpoint = torch.load(Path(path), map_location=bridge.core.embedding.weight.device, weights_only=True)
        if checkpoint.get('bandit_session') and cls is QueryAdaptiveSession:
            raise ValueError('Bandit checkpoint requires BanditQuerySession.load')
        if not checkpoint.get('query_session'):
            raise ValueError('Not a query-adaptive session')
        result = super().load(bridge, path, core_sha256)
        result.query_adapter.load_state_dict(checkpoint['query_adapter'])
        result.query_optimizer.load_state_dict(checkpoint['query_optimizer'])
        result.query_capacity = checkpoint['query_capacity']
        result.query_feedback = checkpoint['query_feedback']
        result.query_version = checkpoint['query_version']
        result.query_updates = checkpoint['query_updates']
        return result
