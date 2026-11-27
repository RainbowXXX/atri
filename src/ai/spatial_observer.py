"""Query-driven spatial input port and LSTM observation-policy experiment.

Controlled six-channel synthetic images are not natural-image understanding.
Read costs count returned scalar values, not sensor access, FLOPs or latency.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Protocol

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .semantic_observer import device_for
from .train_semantics import digest


@dataclass(frozen=True)
class Observation:
    source_id: str
    version: int
    modality: str
    query: Tensor
    values: Tensor
    returned_scalars: int
    region: tuple[int, int, int, int]
    fine: bool
    query_region_map: tuple[int, ...] = (0, 1, 2, 3)
    query_precision_map: tuple[int, ...] = (0, 1)


class ObservationPort(Protocol):
    """Sources interpret their query space, return only selected observations."""
    query_width: int

    def preview(self) -> Tensor: ...

    def observe(self, query: Tensor) -> Observation: ...


class SpatialImagePort:
    """Four spatial cells; query[0:4] selects cell, query[4:6] precision.

    The identifier-only preview is a separate read, charged by returned size.
    Source tensors are cloned; packets never alias the immutable source.
    """
    query_width = 6

    def __init__(self, image: Tensor, source_id: str, version: int = 1):
        if image.shape != (6, 8, 8) or not torch.isfinite(image).all():
            raise ValueError('Finite six-channel 8x8 image required')
        if not source_id or type(version) is not int or version < 1:
            raise ValueError('Source ID and positive version required')
        self._image = image.detach().clone()
        self.source_id, self.version, self.read_log = source_id, version, []

    def preview(self):
        cells = [self._image[:4, y:y + 4, x:x + 4].mean((1, 2))
                 for y, x in ((0, 0), (0, 4), (4, 0), (4, 4))]
        result = torch.stack(cells)
        self.read_log.append({'kind': 'identifier_preview', 'returned_scalars': result.numel()})
        return result

    def observe(self, query):
        if query.shape != (self.query_width,) or not torch.isfinite(query).all():
            raise ValueError('Finite spatial query of width 6 required')
        cell, fine = int(query[:4].argmax()), bool(query[4:].argmax())
        y, x = cell // 2 * 4, cell % 2 * 4
        crop = self._image[:, y:y + 4, x:x + 4]
        values = crop.clone() if fine else crop.mean((1, 2))
        packet = Observation(self.source_id, self.version, 'spatial_signal', query.detach().clone(),
                             values, values.numel(), (y, x, y + 4, x + 4), fine)
        self.read_log.append({'kind': 'fine' if fine else 'coarse', 'cell': cell,
                              'returned_scalars': packet.returned_scalars})
        return packet


class RemappedSpatialPort(SpatialImagePort):
    """A new endpoint revision can interpret action slots differently.

    The mapping is endpoint metadata, never supplied to the model's query
    function. Packets retain the original request and actual region, together
    with the interpretation needed to audit that request.
    """
    def __init__(self, image, source_id, version=1, region_map=(1, 3, 0, 2), precision_map=(1, 0)):
        super().__init__(image, source_id, version)
        if sorted(region_map) != list(range(4)) or sorted(precision_map) != [0, 1]:
            raise ValueError('Query maps must be permutations')
        self.region_map, self.precision_map = tuple(region_map), tuple(precision_map)

    def observe(self, query):
        if query.shape != (6,) or not torch.isfinite(query).all():
            raise ValueError('Finite spatial query of width 6 required')
        cell, fine = self.region_map[int(query[:4].argmax())], self.precision_map[int(query[4:].argmax())]
        packet = super().observe(spatial_query(cell, fine, self._image.device))
        return Observation(packet.source_id, packet.version, packet.modality, query.detach().clone(),
                           packet.values, packet.returned_scalars, packet.region, packet.fine,
                           self.region_map, self.precision_map)


def spatial_query(cell, fine, device='cpu'):
    if cell not in range(4) or fine not in (0, 1):
        raise ValueError('Cell 0..3 and binary precision required')
    return torch.cat((F.one_hot(torch.tensor(cell, device=device), 4),
                      F.one_hot(torch.tensor(fine, device=device), 2))).float()


def board_group(code):
    return hashlib.sha256(str(code).encode()).digest()[0] % 5


def scenes(count, seed, device, split=None):
    """Targets depend on random attributes; identifiers reveal location only.

    Channel 4 is a constant binary attribute, readable coarsely. Channel 5 is
    a zero-mean checkerboard whose phase encodes another bit, requiring detail.
    No target attributes enter the preview or question.
    """
    generator = torch.Generator().manual_seed(seed)
    if split not in (None, 'train', 'test'):
        raise ValueError('Unknown scene split')
    permutations, attributes_list, codes = [], [], []
    while len(codes) < count:
        permutation = torch.randperm(4, generator=generator)
        attributes = torch.randint(0, 2, (4, 2), generator=generator)
        code = int((permutation * 4 ** torch.arange(4)).sum()
                   + 256 * (attributes.flatten() * 2 ** torch.arange(8)).sum())
        if split is not None and (board_group(code) == 0) != (split == 'test'):
            continue
        permutations.append(permutation); attributes_list.append(attributes); codes.append(code)
    permutation, attributes = torch.stack(permutations), torch.stack(attributes_list)
    target = torch.randint(0, 4, (count,), generator=generator)
    task = torch.randint(0, 2, (count,), generator=generator)
    location = (permutation == target[:, None]).long().argmax(-1)
    labels = attributes[torch.arange(count), location, task]
    image = torch.zeros(count, 6, 8, 8)
    checker = (torch.arange(4)[:, None] + torch.arange(4)[None, :]) % 2 * 2 - 1
    for cell in range(4):
        y, x = cell // 2 * 4, cell % 2 * 4
        image[:, :4, y:y + 4, x:x + 4] = F.one_hot(permutation[:, cell], 4).float()[:, :, None, None]
        image[:, 4, y:y + 4, x:x + 4] = (attributes[:, cell, 0] * 2 - 1)[:, None, None]
        image[:, 5, y:y + 4, x:x + 4] = (attributes[:, cell, 1] * 2 - 1)[:, None, None] * checker
    return {k: v.to(device) for k, v in {'images': image, 'target': target, 'task': task,
                                       'location': location, 'labels': labels,
                                       'board_code': torch.tensor(codes)}.items()}


class SpatialObserver(nn.Module):
    """LSTM emits a vector query, then reasons over the selected packet only."""
    def __init__(self, width=64):
        super().__init__()
        self.width = width
        self.preview_encoder = nn.Linear(12, width)
        self.norm = nn.RMSNorm(width)
        self.controller = nn.LSTM(width, width, batch_first=True)
        self.query_head = nn.Linear(width, 6)
        self.coarse_encoder = nn.Linear(6, width)
        self.fine_encoder = nn.Linear(96, width)
        self.reasoner = nn.LSTMCell(width, width)
        self.answer_head = nn.Linear(width, 2)

    def query(self, preview, target, task):
        batch = preview.shape[0]
        coordinates = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]],
                                   device=preview.device, dtype=preview.dtype).expand(batch, -1, -1)
        question = torch.cat((F.one_hot(target, 4), F.one_hot(task, 2)), -1).float()
        tokens = torch.cat((preview, coordinates, question[:, None].expand(-1, 4, -1)), -1)
        encoded = self.norm(self.preview_encoder(tokens))
        _, (hidden, cell) = self.controller(encoded)
        return self.query_head(hidden[-1]), (hidden[-1], cell[-1])

    def answer(self, values, fine, state):
        encoded = self.fine_encoder(values.flatten(1)) if fine else self.coarse_encoder(values)
        hidden, _ = self.reasoner(F.silu(encoded), state)
        return self.answer_head(hidden)


def preview_batch(images):
    return torch.stack([images[:, :4, y:y + 4, x:x + 4].mean((2, 3))
                        for y, x in ((0, 0), (0, 4), (4, 0), (4, 4))], 1)


def crop_batch(images, location):
    patches = torch.stack([images[:, :, y:y + 4, x:x + 4]
                           for y, x in ((0, 0), (0, 4), (4, 0), (4, 4))], 1)
    return patches[torch.arange(len(images), device=images.device), location]


def train(args):
    if args.output.exists():
        raise ValueError('Fresh run directory required')
    device = device_for(args.device)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    model = SpatialObserver(args.width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    args.output.mkdir(parents=True)
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    history, seen_boards = [], set()
    for step in range(args.steps):
        # Each step has an independently seeded synthetic scene batch.
        batch = scenes(args.batch, args.seed * 100000 + step, device, split='train')
        seen_boards.update(batch['board_code'].cpu().tolist())
        query, state = model.query(preview_batch(batch['images']), batch['target'], batch['task'])
        crop = crop_batch(batch['images'], batch['location'])
        # Coarse tasks see both readers during training; detailed tasks see fine.
        coarse_logits = model.answer(crop.mean((2, 3)), False, state)
        fine_logits = model.answer(crop, True, state)
        coarse_mask = batch['task'] == 0
        coarse_loss = F.cross_entropy(coarse_logits[coarse_mask], batch['labels'][coarse_mask]) if coarse_mask.any() else query.sum() * 0
        loss = (F.cross_entropy(query[:, :4], batch['location'])
                + F.cross_entropy(query[:, 4:], batch['task'])
                + F.cross_entropy(fine_logits, batch['labels']) + coarse_loss)
        optimizer.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite loss')
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step == 0 or (step + 1) % 100 == 0:
            history.append({'step': step + 1, 'loss': loss.item()})
            print(json.dumps(history[-1]), flush=True)
    checkpoint = {'task': 'spatial_query_observer', 'model': model.state_dict(), 'width': args.width,
                  'optimizer': optimizer.state_dict(),
                  'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  'initial': initial, 'history': history,
                  'training_board_codes': sorted(seen_boards),
                  'limitation': 'Synthetic identifier/bit images, supervised oracle crops during training; no language-core integration or natural-image understanding.'}
    torch.save(checkpoint, args.output / 'checkpoint.pt')


@torch.no_grad()
def evaluate(args):
    if args.output.exists():
        raise ValueError('Fresh report required')
    device = device_for(args.device)
    torch.set_num_threads(2)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if checkpoint['task'] != 'spatial_query_observer':
        raise ValueError('Wrong checkpoint task')
    model = SpatialObserver(checkpoint['width']).to(device).eval()
    model.load_state_dict(checkpoint['initial'] if args.initial else checkpoint['model'])
    before = {k: v.clone() for k, v in model.state_dict().items()}
    data = scenes(args.examples, args.seed, device, split='test')
    assert not set(data['board_code'].cpu().tolist()) & set(checkpoint['training_board_codes'])
    records = []
    for index in range(args.examples):
        image = data['images'][index]
        question = {k: data[k][index:index + 1] for k in ('target', 'task')}
        for mode in ('learned', 'fixed_coarse', 'fixed_fine', 'wrong_region', 'blank'):
            source = SpatialImagePort(image, f'{args.seed}:{index}')
            preview = source.preview()
            query, state = model.query(preview[None], **question)
            request = query[0].clone()
            chosen = int(request[:4].argmax())
            if mode == 'fixed_coarse':
                request[4:] = torch.tensor([1., 0.], device=device)
            elif mode == 'fixed_fine':
                request[4:] = torch.tensor([0., 1.], device=device)
            elif mode == 'wrong_region':
                request[:4] = F.one_hot(torch.tensor((chosen + 1) % 4, device=device), 4).float()
            packet = source.observe(request)
            values = packet.values if mode != 'blank' else torch.zeros_like(packet.values)
            answer = int(model.answer(values[None], packet.fine, state).argmax())
            records.append({'index': index, 'mode': mode, 'target': int(question['target']),
                            'board_code': int(data['board_code'][index]),
                            'task': int(question['task']), 'label': int(data['labels'][index]), 'answer': answer,
                            'location': int(data['location'][index]), 'selected': int(request[:4].argmax()),
                            'fine': packet.fine, 'returned_scalars': sum(r['returned_scalars'] for r in source.read_log),
                            'region': list(packet.region), 'query': request.cpu().tolist(),
                            'source_id': packet.source_id, 'version': packet.version})
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())
    measurements = {}
    for mode in ('learned', 'fixed_coarse', 'fixed_fine', 'wrong_region', 'blank'):
        rows = [r for r in records if r['mode'] == mode]
        measurements[mode] = {'examples': len(rows), 'accuracy': sum(r['label'] == r['answer'] for r in rows) / len(rows),
                              'location_accuracy': sum(r['selected'] == r['location'] for r in rows) / len(rows),
                              'fine_rate': sum(r['fine'] for r in rows) / len(rows),
                              'mean_returned_scalars': sum(r['returned_scalars'] for r in rows) / len(rows),
                              'by_task': {str(t): {'examples': len(group := [r for r in rows if r['task'] == t]),
                                                  'accuracy': sum(r['label'] == r['answer'] for r in group) / max(1, len(group))}
                                          for t in (0, 1)}}
    output = {'measurements': measurements, 'records': records, 'checkpoint_sha256': digest(args.checkpoint),
              'evaluated_weights': 'initial' if args.initial else 'trained',
              'unique_boards': len(set(data['board_code'].cpu().tolist())),
              'unique_requests': len({(r['board_code'], r['target'], r['task']) for r in records}),
              'training_boards_disjoint': True,
              'parameters_unchanged': True,
              'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              'limitation': 'Synthetic spatial input port, supervised action learning; returned scalar count includes identifier preview and selected packet, not total compute. Same-trained-reader ablations, not separately trained baselines. No commonsense or language/vision integration claim.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps(measurements), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('train')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--width', type=int, default=64)
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--seed', type=int, default=61)
    p.add_argument('--device', default='cuda')
    p = sub.add_parser('evaluate')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--examples', type=int, default=512)
    p.add_argument('--seed', type=int, default=61002)
    p.add_argument('--initial', action='store_true', help='Evaluate the saved untrained initialization')
    p.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.command == 'train':
        if min(args.steps, args.batch, args.width, args.lr) <= 0:
            parser.error('Positive training settings required')
        train(args)
    else:
        if args.examples < 1:
            parser.error('Positive example count required')
        evaluate(args)


if __name__ == '__main__':
    main()
