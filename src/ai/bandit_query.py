"""Query policy learning from scalar feedback on actually sampled observations.

No correct action targets are accepted by this API. Rewards still require an
external verifier; this is contextual-bandit learning, not unsupervised agency.
"""
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from .query_adaptation import QueryAdaptiveSession


@dataclass(frozen=True)
class QueryTrial:
    base: torch.Tensor
    slots: torch.Tensor
    probabilities: tuple[torch.Tensor, torch.Tensor]
    temperature: float
    epsilon: float
    policy_updates: int
    version: int

    def requests(self):
        return torch.cat((nn.functional.one_hot(self.slots[:, 0], 4),
                          nn.functional.one_hot(self.slots[:, 1], 2)), -1).float()


class BanditQuerySession(QueryAdaptiveSession):
    def __init__(self, bridge, **kwargs):
        super().__init__(bridge, **kwargs)
        self.policy_rng = torch.Generator(device=self.device).manual_seed(kwargs.get('seed', 42) + 10000)
        self.bandit_trials = 0

    def set_query_version(self, version):
        if type(version) is not int or version < 1 or version < self.query_version:
            raise ValueError('Positive nonstale query version required')
        if version > self.query_version:
            self.query_feedback.clear()
            self.query_version = version

    def _probabilities(self, base, temperature, epsilon):
        logits = base + self.query_adapter(base)
        return tuple((1 - epsilon) * (logits[:, part] / temperature).softmax(-1) + epsilon / n
                     for part, n in ((slice(0, 4), 4), (slice(4, 6), 2)))

    @torch.no_grad()
    def sample_query(self, preview, questions, temperature=3., epsilon=.2):
        if temperature <= 0 or not 0 <= epsilon < 1 or self.query_version < 1:
            raise ValueError('Positive temperature, epsilon in [0,1), and active version required')
        base, _ = self.bridge.query(preview, questions)
        probabilities = self._probabilities(base, temperature, epsilon)
        slots = torch.cat([torch.multinomial(p, 1, generator=self.policy_rng) for p in probabilities], -1)
        return QueryTrial(base.detach().clone(), slots.detach().clone(),
                          tuple(p.detach().clone() for p in probabilities), temperature, epsilon,
                          self.query_updates, self.query_version)

    def observe_rewards(self, trial, rewards, entropy_weight=.005):
        """One on-policy REINFORCE update; reject reused/stale proposals.

        A leave-one-out batch baseline reduces variance without using correct
        action labels. Only the sampled action's scalar reward is available.
        """
        if trial.policy_updates != self.query_updates or trial.version != self.query_version:
            raise ValueError('Stale policy proposal; sample a new query')
        count = len(trial.base)
        rewards = torch.as_tensor(rewards, dtype=trial.base.dtype, device=self.device).detach()
        if (count < 2 or rewards.shape != (count,) or not torch.isfinite(rewards).all()
                or entropy_weight < 0):
            raise ValueError('At least two finite scalar rewards and nonnegative entropy weight required')
        probabilities = self._probabilities(trial.base.detach(), trial.temperature, trial.epsilon)
        if any(not torch.equal(p.detach(), old) for p, old in zip(probabilities, trial.probabilities)):
            raise ValueError('Policy probabilities changed since proposal')
        baseline = (rewards.sum() - rewards) / (count - 1)
        advantages = rewards - baseline
        log_probability = sum(p.gather(1, trial.slots[:, i:i + 1]).log().squeeze(-1)
                              for i, p in enumerate(probabilities))
        entropy = sum(-(p * p.log()).sum(-1).mean() for p in probabilities)
        loss = -(advantages * log_probability).mean() - entropy_weight * entropy
        self.query_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.query_adapter.parameters(), 1.)
        self.query_optimizer.step()
        self.query_updates += 1
        self.bandit_trials += count
        return {'loss': float(loss.detach()), 'mean_reward': float(rewards.mean()),
                'entropy': float(entropy.detach()), 'trials': count, 'policy_updates': self.query_updates}

    def checkpoint(self, core_sha256):
        result = super().checkpoint(core_sha256)
        result.update(bandit_session=True, policy_rng=self.policy_rng.get_state(), bandit_trials=self.bandit_trials)
        return result

    @classmethod
    def load(cls, bridge, path, core_sha256):
        cp = torch.load(Path(path), map_location=bridge.core.embedding.weight.device, weights_only=True)
        if not cp.get('bandit_session'):
            raise ValueError('Not a bandit query session')
        session = super().load(bridge, path, core_sha256)
        session.policy_rng.set_state(cp['policy_rng'].cpu())
        session.bandit_trials = cp['bandit_trials']
        return session
