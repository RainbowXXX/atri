"""Replay every query optimizer step and reconstruct sampled observation rewards."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn

from ai.spatial_observer import RemappedSpatialPort, scenes, spatial_query, preview_batch
from ai.spatial_language import questions
from ai.train_query_adaptation import MAPS
from ai.train_spatial_facts import load_bridge
from ai.train_semantics import digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reports', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    if args.output.exists():
        raise ValueError('Fresh audit required')
    torch.set_num_threads(2)
    device = torch.device(args.device)
    audits = []
    for path in args.reports:
        r = json.loads(path.read_text()); c = r['config']
        reload = json.loads(path.with_stem(path.stem + '-reload').read_text())
        assert reload['source_report_sha256'] == digest(path)
        assert reload['stages'] == r['stages'] and reload['all_outputs_and_queries_exact'] and reload['feedback_cleared']
        assert digest(Path(c['core'])) == r['core_sha256'] and digest(Path(c['bridge'])) == r['bridge_sha256']
        bridge = load_bridge(Path(c['core']), Path(c['bridge']), device)
        checkpoints = {s['stage']: torch.load(s['saved_session'], map_location=device, weights_only=True) for s in r['stages']}
        initial, final = checkpoints['initial'], checkpoints['learned_v2']
        assert initial['bandit_trials'] == initial['query_updates'] == 0
        policy = nn.Linear(6, 6).to(device)
        policy.load_state_dict(initial['query_adapter'])
        optimizer = torch.optim.AdamW(policy.parameters(), lr=.02)
        rng = torch.Generator(device=device)
        rng.set_state(initial['policy_rng'].cpu())
        training_codes = set()
        assert len(r['training']) == 2 * c['steps']
        for index, step in enumerate(r['training']):
            version, local = index // c['steps'] + 1, index % c['steps'] + 1
            assert step['version'] == version and step['step'] == local
            assert step['scene_seed'] == c['seed'] * 1000000 + version * 10000 + local - 1
            source = scenes(c['batch'], step['scene_seed'], 'cpu', 'train')
            assert step['board_codes'] == source['board_code'].tolist()
            training_codes.update(step['board_codes'])
            base = torch.tensor(step['base'], device=device)
            if local in (1, c['steps']):
                with torch.no_grad():
                    reconstructed, _ = bridge.query(preview_batch(source['images']).to(device), questions(source))
                torch.testing.assert_close(base, reconstructed, rtol=0, atol=0)
            logits = base + policy(base)
            probabilities = tuple(.8 * (logits[:, part] / 3.).softmax(-1) + .2 / n
                                  for part, n in ((slice(0, 4), 4), (slice(4, 6), 2)))
            for a, saved in zip(probabilities, step['probabilities'], strict=True):
                torch.testing.assert_close(a.detach(), torch.tensor(saved, device=device), rtol=0, atol=0)
            actions = torch.cat([torch.multinomial(p.detach(), 1, generator=rng) for p in probabilities], -1)
            assert actions.tolist() == step['slots']
            reconstructed_rewards = []
            for i, (slots, logged) in enumerate(zip(step['slots'], step['observations'], strict=True)):
                port = RemappedSpatialPort(source['images'][i], f'{version}:{local-1}:{i}', version,
                                           region_map=MAPS[version][0], precision_map=MAPS[version][1])
                port.preview()
                packet = port.observe(spatial_query(*slots))
                assert packet.values.tolist() == logged['values']
                assert packet.fine == logged['fine'] and list(packet.region) == logged['region']
                cost = sum(read['returned_scalars'] for read in port.read_log)
                identifiers = packet.values[:4].mean((1, 2)) if packet.fine else packet.values[:4]
                success = int(identifiers.argmax()) == int(source['target'][i]) and (packet.fine or source['task'][i] == 0)
                assert logged['returned_scalars'] == cost and logged['sufficient'] == bool(success)
                reward = float(success) - c['cost_weight'] * cost / 112
                reconstructed_rewards.append(reward)
            assert reconstructed_rewards == step['rewards']
            rewards = torch.tensor(reconstructed_rewards, device=device)
            advantages = rewards - (rewards.sum() - rewards) / (c['batch'] - 1)
            logp = sum(p.gather(1, actions[:, i:i+1]).log().squeeze(-1) for i, p in enumerate(probabilities))
            entropy = sum(-(p * p.log()).sum(-1).mean() for p in probabilities)
            loss = -(advantages * logp).mean() - .005 * entropy
            assert float(loss.detach()) == step['update']['loss']
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.)
            optimizer.step()
            if local == c['steps']:
                saved = checkpoints[f'learned_v{version}']
                for key, v in policy.state_dict().items():
                    torch.testing.assert_close(v, saved['query_adapter'][key], rtol=0, atol=0)
                assert torch.equal(rng.get_state(), saved['policy_rng'].cpu())
                expected = optimizer.state_dict()
                for key, state in expected['state'].items():
                    for name, value in state.items():
                        torch.testing.assert_close(value, saved['query_optimizer']['state'][key][name].to(value.device), rtol=0, atol=0)
        assert final['query_updates'] == 2 * c['steps'] and final['bandit_trials'] == 2 * c['steps'] * c['batch']
        assert torch.equal(rng.get_state(), final['policy_rng'].cpu())
        test = scenes(c['examples'], c['seed'] * 1000 + 3, 'cpu', 'test')
        assert not training_codes & set(test['board_code'].tolist())
        for stage in r['stages']:
            cp = checkpoints[stage['stage']]
            assert cp['updates'] == 0 and not cp['observed'] and not cp['feedback'] and not cp['query_feedback']
            assert all(torch.equal(v, initial['adapter'][k]) for k, v in cp['adapter'].items())
            assert cp['query_version'] == stage['version']
            assert not any(key.startswith('core.') for key in cp)
            assert cp['core_sha256'] == r['core_sha256']
            region_map, precision_map = MAPS[stage['version']]
            for row in stage['evaluation']['records']:
                i = row['index']
                assert row['board_code'] == int(test['board_code'][i])
                assert row['target'] == int(test['target'][i]) and row['task'] == int(test['task'][i])
                assert row['location'] == int(test['location'][i])
                port = RemappedSpatialPort(test['images'][i], 'audit', stage['version'], region_map, precision_map)
                packet = port.observe(torch.tensor(row['query']))
                assert row['selected'] == region_map[int(packet.query[:4].argmax())]
                assert row['fine'] == packet.fine and row['region'] == list(packet.region)
                assert row['returned_scalars'] == 16 + packet.returned_scalars
                y, x = row['location'] // 2 * 4, row['location'] % 2 * 4
                bit = int(test['images'][i, 4, y, x] > 0) if row['task'] == 0 else int(test['images'][i, 5, y, x] < 0)
                assert row['label'] == ('one' if bit else 'zero')
                assert row['answer'] == bridge.core.text_tokenizer.decode(row['tokens']).strip()
            for mode, metrics in stage['evaluation']['metrics'].items():
                rows = [x for x in stage['evaluation']['records'] if x['mode'] == mode]
                assert metrics['accuracy'] == sum(x['answer'] == x['label'] for x in rows) / len(rows)
                assert metrics['region_accuracy'] == sum(x['selected'] == x['location'] for x in rows) / len(rows)
                assert metrics['fine_rate'] == sum(x['fine'] for x in rows) / len(rows)
                assert metrics['mean_returned_scalars'] == sum(x['returned_scalars'] for x in rows) / len(rows)
        audits.append({'report': str(path), 'full_optimizer_steps_replayed_exactly': final['query_updates'],
                       'actual_training_reads_verified': final['bandit_trials'], 'training_unique_boards': len(training_codes),
                       'test_unique_boards': len(set(test['board_code'].tolist())),
                       'all_reloaded_queries_and_text_exact': True, 'sampling_rng_replayed_exactly': True})
    args.output.write_text(json.dumps({'passed': True, 'audits': audits,
                         'limitation': 'All query optimizer steps replayed from recorded frozen-core features; four boundary batches recomputed through the core. Does not establish autonomous reward discovery or broad commonsense.'}, indent=2) + '\n')
    print(args.output.read_text())


if __name__ == '__main__':
    main()
