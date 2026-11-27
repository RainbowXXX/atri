"""Question-only resolution of learned fact provenance, with ambiguity rejection."""

import math

import torch


class ProvenanceScope:
    """Stores question vectors only; answers remain in session parameters."""
    def __init__(self, query, tokenizer, threshold, max_question=96):
        if not math.isfinite(threshold) or not -1 <= threshold <= 1 or max_question < 1:
            raise ValueError('Finite cosine threshold and positive question limit required')
        if any(parameter.requires_grad for parameter in query.parameters()):
            raise ValueError('Scope query must be frozen')
        self.query, self.tokenizer = query.eval(), tokenizer
        self.threshold, self.max_question = threshold, max_question
        self.keys = {}

    @property
    def config(self):
        return {'threshold': self.threshold, 'max_question': self.max_question, 'width': self.query.width}

    @torch.no_grad()
    def vector(self, question):
        tokens = self.tokenizer.encode(question).ids[:self.max_question]
        if not tokens:
            raise ValueError('Nonempty scope question required')
        return self.query.query(tokens).detach()

    @torch.no_grad()
    def resolve(self, question, provenance):
        if question in provenance:
            return {'kind': 'exact', 'question': question, 'similarity': 1., 'candidates': 1}
        if not provenance:
            return {'kind': 'unobserved', 'question': None, 'similarity': None, 'candidates': 0}
        self.keys = {key: value for key, value in self.keys.items() if key in provenance}
        names = list(provenance)
        for name in names:
            if name not in self.keys:
                self.keys[name] = self.vector(name)
        scores = torch.stack([self.keys[name] for name in names]) @ self.vector(question)
        eligible = (scores >= self.threshold).nonzero().flatten().tolist()
        best = float(scores.max())
        if len(eligible) != 1:
            return {'kind': 'ambiguous' if eligible else 'unobserved', 'question': None,
                    'similarity': best, 'candidates': len(eligible)}
        return {'kind': 'semantic', 'question': names[eligible[0]],
                'similarity': float(scores[eligible[0]]), 'candidates': 1}
