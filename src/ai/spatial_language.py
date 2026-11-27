"""Frozen FineWeb language LSTM: question/preview -> query -> packet -> text.

Only connector weights learn. Oracle crops/action labels supervise training;
evaluation calls discrete source ports and greedily decodes the full vocabulary.
"""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .generate import load_core
from .language import EOS
from .semantic_observer import device_for
from .spatial_observer import SpatialImagePort, scenes, preview_batch, crop_batch
from .train_semantics import digest

MODES = ('learned', 'fixed_coarse', 'fixed_fine', 'wrong_region', 'blank')


class SpatialLanguageBridge(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core.eval().requires_grad_(False)
        width = core.embedding.embedding_dim
        self.preview_encoder = nn.Sequential(nn.Linear(16, width), nn.SiLU(), nn.Linear(width, width))
        self.query_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 6))
        self.coarse_encoder = nn.Sequential(nn.Linear(6, width), nn.SiLU(), nn.Linear(width, width))
        self.fine_encoder = nn.Sequential(nn.Linear(96, width), nn.SiLU(), nn.Linear(width, width))

    def connector_state(self):
        return {k: v for k, v in self.state_dict().items() if not k.startswith('core.')}

    def restore(self, state):
        expected = self.connector_state()
        if set(expected) != set(state):
            raise ValueError('Connector keys differ')
        self.load_state_dict(state, strict=False)

    def ids(self, text):
        tokenizer = getattr(self.core, 'text_tokenizer', None)
        tokens = tokenizer.encode(text).ids if tokenizer else list(text.encode())
        if not tokens:
            raise ValueError('Spatial bridge requires a tokenizer preserving nonempty marker text')
        return tokens

    @property
    def eos(self):
        tokenizer = getattr(self.core, 'text_tokenizer', None)
        return tokenizer.token_to_id('[EOS]') if tokenizer else EOS

    def tokens(self, rows, device):
        # Explicit left-space padding; no answer or action labels enter the prompt.
        pad = self.ids(' ')[0]
        length = max(32, max(map(len, rows)))
        return torch.tensor([[pad] * (length - len(r)) + r for r in rows], device=device)

    def query(self, preview, questions, recurrent_adapter=None):
        if preview.shape != (len(questions), 4, 4):
            raise ValueError('One identifier-only preview per question required')
        device = preview.device
        marker = torch.tensor([self.ids('\n')] * len(questions), device=device)
        _, state = self.core.hidden_advance(marker, embedding_offset=self.preview_encoder(preview.flatten(1)),
                                           recurrent_adapter=recurrent_adapter)
        hidden, state = self.core.hidden_advance(self.tokens([self.ids(q) for q in questions], device), state,
                                                recurrent_adapter=recurrent_adapter)
        return self.query_head(hidden[:, -1]), state

    def read(self, values, fine, state, recurrent_adapter=None):
        encoded = self.fine_encoder(values.flatten(1)) if fine else self.coarse_encoder(values)
        return self.read_encoded(encoded, state, recurrent_adapter)

    def read_encoded(self, encoded, state, recurrent_adapter=None):
        marker = torch.tensor([self.ids('\n')] * len(encoded), device=encoded.device)
        return self.core.hidden_advance(marker, state, embedding_offset=encoded,
                                        recurrent_adapter=recurrent_adapter)[1]

    def answer_loss(self, encoded, state, labels, recurrent_adapter=None):
        answers = ['one' if int(x) else 'zero' for x in labels]
        logits, targets = self.text_logits(encoded, state, answers, recurrent_adapter)
        return F.cross_entropy(logits.flatten(0, 1), targets.flatten())

    def text_logits(self, encoded, state, answers, recurrent_adapter=None):
        """Teacher-forced text targets; generation below never receives them."""
        if len(answers) != len(encoded) or any(not a.strip() for a in answers):
            raise ValueError('One nonempty text answer per observation required')
        state = self.read_encoded(encoded, state, recurrent_adapter)
        prefix = self.ids('\nAnswer:')
        answers = [self.ids(' ' + a) + [self.eos] for a in answers]
        length = max(map(len, answers))
        rows = [prefix + a[:-1] + [self.eos] * (length - len(a)) for a in answers]
        inputs = torch.tensor(rows, device=encoded.device)
        hidden, _ = self.core.hidden_advance(inputs, state, recurrent_adapter=recurrent_adapter)
        logits = self.core.head(hidden[:, len(prefix) - 1:])
        targets = torch.full((len(answers), length), -100, device=encoded.device, dtype=torch.long)
        for i, a in enumerate(answers):
            targets[i, :len(a)] = torch.tensor(a, device=encoded.device)
        return logits, targets

    @torch.no_grad()
    def answer(self, values, fine, state, max_tokens=8, recurrent_adapter=None):
        state = self.read(values, fine, state, recurrent_adapter)
        tokens = torch.tensor([self.ids('\nAnswer:')], device=values.device)
        hidden, state = self.core.hidden_advance(tokens, state, recurrent_adapter=recurrent_adapter)
        output = []
        for _ in range(max_tokens):
            token = int(self.core.head(hidden[:, -1]).argmax(-1))
            if token == self.eos:
                break
            output.append(token)
            hidden, state = self.core.hidden_advance(torch.tensor([[token]], device=values.device), state,
                                                    recurrent_adapter=recurrent_adapter)
        tokenizer = getattr(self.core, 'text_tokenizer', None)
        text = tokenizer.decode(output) if tokenizer else bytes(output).decode(errors='replace')
        return text.strip(), output


def questions(batch):
    return [f'Question: What is the {("detail" if t else "coarse")} bit of object {i}?\nObserve:'
            for i, t in zip(batch['target'].tolist(), batch['task'].tolist())]


def config(args):
    return {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}


def train(args):
    if args.output.exists():
        raise ValueError('Fresh output directory required')
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = device_for(args.device)
    core_hash = digest(args.core)
    model = SpatialLanguageBridge(load_core(args.core, device)).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    initial = {k: v.detach().clone() for k, v in model.connector_state().items()}
    frozen = {k: v.detach().clone() for k, v in model.core.state_dict().items()}
    args.output.mkdir(parents=True)
    history, seen = [], set()
    for step in range(args.steps):
        batch = scenes(args.batch, args.seed * 100000 + step, device, 'train')
        seen.update(batch['board_code'].tolist())
        query, state = model.query(preview_batch(batch['images']), questions(batch))
        crop = crop_batch(batch['images'], batch['location'])
        # Detailed tasks require fine packets. Coarse tasks train both readers.
        fine = (batch['task'] == 1) | (torch.arange(args.batch, device=device) % 2 == step % 2)
        encoded = torch.where(fine[:, None], model.fine_encoder(crop.flatten(1)),
                              model.coarse_encoder(crop.mean((2, 3))))
        answer_loss = model.answer_loss(encoded, state, batch['labels'])
        loss = answer_loss + F.cross_entropy(query[:, :4], batch['location']) + F.cross_entropy(query[:, 4:], batch['task'])
        optimizer.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite loss')
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.)
        optimizer.step()
        if step == 0 or (step + 1) % 100 == 0:
            row = {'step': step + 1, 'loss': float(loss.detach()), 'answer_loss': float(answer_loss.detach()),
                   'location_accuracy': float((query[:, :4].argmax(-1) == batch['location']).float().mean()),
                   'precision_accuracy': float((query[:, 4:].argmax(-1) == batch['task']).float().mean())}
            history.append(row)
            print(json.dumps(row), flush=True)
    assert all(torch.equal(v, model.core.state_dict()[k]) for k, v in frozen.items())
    assert all(p.grad is None for p in model.core.parameters())
    torch.save({'task': 'spatial_language_bridge', 'connectors': model.connector_state(),
                'initial': initial, 'core_sha256': core_hash, 'core_path': str(args.core),
                'optimizer': optimizer.state_dict(), 'history': history, 'config': config(args),
                'training_board_codes': sorted(seen), 'core_unchanged': True,
                'trainable_parameters': sum(p.numel() for p in params)}, args.output / 'checkpoint.pt')


@torch.no_grad()
def evaluate(args):
    if args.output.exists():
        raise ValueError('Fresh report required')
    torch.set_num_threads(2)
    device = device_for(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if checkpoint['task'] != 'spatial_language_bridge' or digest(args.core) != checkpoint['core_sha256']:
        raise ValueError('Wrong checkpoint/core')
    model = SpatialLanguageBridge(load_core(args.core, device)).to(device).eval()
    model.restore(checkpoint['initial'] if args.initial else checkpoint['connectors'])
    before = {k: v.clone() for k, v in model.state_dict().items()}
    data = scenes(args.examples, args.seed, device, 'test')
    assert not set(data['board_code'].tolist()) & set(checkpoint['training_board_codes'])
    records = []
    prompts = questions(data)
    for index in range(args.examples):
        for mode in MODES:
            port = SpatialImagePort(data['images'][index], f'{args.seed}:{index}')
            query, state = model.query(port.preview()[None], [prompts[index]])
            request = query[0].clone()
            selected = int(request[:4].argmax())
            if mode in ('fixed_coarse', 'fixed_fine'):
                request[4:] = torch.tensor([1., 0.] if mode == 'fixed_coarse' else [0., 1.], device=device)
            elif mode == 'wrong_region':
                request[:4] = F.one_hot(torch.tensor((selected + 1) % 4, device=device), 4).float()
            packet = port.observe(request)
            values = packet.values if mode != 'blank' else torch.zeros_like(packet.values)
            text, tokens = model.answer(values[None], packet.fine, state)
            records.append({'index': index, 'mode': mode, 'question': prompts[index],
                            'board_code': int(data['board_code'][index]), 'target': int(data['target'][index]),
                            'task': int(data['task'][index]), 'label': 'one' if data['labels'][index] else 'zero',
                            'answer': text, 'tokens': tokens, 'location': int(data['location'][index]),
                            'selected': int(request[:4].argmax()), 'fine': packet.fine, 'query': request.tolist(),
                            'region': list(packet.region), 'source_id': packet.source_id, 'version': packet.version,
                            'returned_scalars': sum(r['returned_scalars'] for r in port.read_log)})
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())
    measurements = {}
    for mode in MODES:
        rows = [r for r in records if r['mode'] == mode]
        measurements[mode] = {'accuracy': sum(r['answer'] == r['label'] for r in rows) / len(rows),
                              'location_accuracy': sum(r['selected'] == r['location'] for r in rows) / len(rows),
                              'precision_accuracy': sum(int(r['fine']) == r['task'] for r in rows) / len(rows),
                              'mean_returned_scalars': sum(r['returned_scalars'] for r in rows) / len(rows),
                              'by_task': {str(t): {'examples': len(g := [r for r in rows if r['task'] == t]),
                                                 'accuracy': sum(r['answer'] == r['label'] for r in g) / max(1, len(g))}
                                          for t in (0, 1)}}
    report = {'measurements': measurements, 'records': records, 'config': config(args),
              'core_sha256': digest(args.core), 'checkpoint_sha256': digest(args.checkpoint),
              'training_boards_disjoint': True, 'parameters_unchanged': True,
              'evaluated_weights': 'initial' if args.initial else 'trained',
              'limitation': 'Synthetic six-channel scenes, eight question templates; supervised oracle crops/actions at training. Frozen language core, full-vocabulary greedy decoding. No natural vision, general commonsense or online learning evidence. Costs are returned scalars including preview, not compute.'}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(measurements), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('train', 'evaluate'):
        p = sub.add_parser(command)
        p.add_argument('--core', type=Path, default=Path('runs/edu-qa/checkpoint.pt'))
        p.add_argument('--output', required=True, type=Path)
        p.add_argument('--device', default='cuda')
        if command == 'train':
            p.add_argument('--seed', type=int, default=63)
            p.add_argument('--steps', type=int, default=1000)
            p.add_argument('--batch', type=int, default=32)
            p.add_argument('--lr', type=float, default=.001)
        else:
            p.add_argument('--checkpoint', type=Path, required=True)
            p.add_argument('--examples', type=int, default=256)
            p.add_argument('--seed', type=int, default=63002)
            p.add_argument('--initial', action='store_true')
    args = parser.parse_args()
    if args.command == 'train':
        if min(args.steps, args.batch, args.lr) <= 0:
            parser.error('Positive training settings required')
        train(args)
    else:
        if args.examples < 1:
            parser.error('Positive evaluation size required')
        evaluate(args)


if __name__ == '__main__':
    main()
