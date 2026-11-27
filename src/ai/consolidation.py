"""Online synaptic-importance consolidation for session-local parameters."""

import math

import torch


class SynapticConsolidation:
    """Accumulate loss-reducing parameter motion without storing past examples.

    Each feedback update is a consolidation interval. Importance is decayed at
    interval boundaries; this does not remove a superseded source's influence.
    """
    def __init__(self, module, weight, decay=.95, epsilon=.001):
        if not math.isfinite(weight) or weight <= 0 or not 0 <= decay <= 1 or not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("Positive finite weight/epsilon and decay in [0, 1] required")
        self.weight, self.decay, self.epsilon = weight, decay, epsilon
        self.parameters = dict(module.named_parameters())
        self.reference = {k: p.detach().clone() for k, p in self.parameters.items()}
        self.importance = {k: torch.zeros_like(p) for k, p in self.parameters.items()}
        self.intervals = 0

    def penalty(self):
        return self.weight * sum((self.importance[k] * (p - self.reference[k]).square()).sum()
                                 for k, p in self.parameters.items())

    def begin(self):
        self.start = {k: p.detach().clone() for k, p in self.parameters.items()}
        self.path = {k: torch.zeros_like(p) for k, p in self.parameters.items()}

    def gradients(self, task_loss):
        # Use unregularized task gradients so the importance estimate does not
        # recursively treat its own penalty as evidence to protect a parameter.
        gradients = torch.autograd.grad(task_loss, tuple(self.parameters.values()), retain_graph=True)
        return {k: g.detach() for k, g in zip(self.parameters, gradients, strict=True)}

    @torch.no_grad()
    def before_step(self):
        return {k: p.detach().clone() for k, p in self.parameters.items()}

    @torch.no_grad()
    def after_step(self, before, gradients):
        for k, p in self.parameters.items():
            self.path[k].add_(-gradients[k] * (p - before[k]))

    @torch.no_grad()
    def finish(self):
        for k, p in self.parameters.items():
            contribution = (self.path[k] / ((p - self.start[k]).square() + self.epsilon)).clamp_min(0)
            self.importance[k].mul_(self.decay).add_(contribution)
            self.reference[k].copy_(p)
        self.intervals += 1
        del self.start, self.path

    def state_dict(self):
        return {"weight": self.weight, "decay": self.decay, "epsilon": self.epsilon,
                "reference": self.reference, "importance": self.importance, "intervals": self.intervals}

    def load_state_dict(self, state):
        if (state["weight"], state["decay"], state["epsilon"]) != (self.weight, self.decay, self.epsilon):
            raise ValueError("Consolidation configuration differs")
        for name in ("reference", "importance"):
            values = state[name]
            if values.keys() != self.parameters.keys() or any(values[k].shape != p.shape for k, p in self.parameters.items()):
                raise ValueError("Consolidation parameter shapes differ")
            if any(not torch.isfinite(v).all() for v in values.values()):
                raise ValueError("Nonfinite consolidation state")
            if name == "importance" and any((v < 0).any() for v in values.values()):
                raise ValueError("Importance must be nonnegative")
            setattr(self, name, {k: v.detach().clone() for k, v in values.items()})
        self.intervals = state["intervals"]
