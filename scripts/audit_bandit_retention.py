"""Audit coexistence of learned query rewards, text feedback and packet replay."""
import argparse
import json
from pathlib import Path
import random

import torch

from ai.bandit_query import BanditQuerySession
from ai.bandit_retention import summarize
from ai.qa import read_split, normalized
from ai.spatial_language import questions
from ai.spatial_observer import scenes, preview_batch, RemappedSpatialPort, spatial_query
from ai.train_query_adaptation import MAPS
from ai.train_spatial_facts import load_bridge, feedback_scenes
from ai.train_semantics import digest


def same_parameters(a, b):
    assert set(a) == set(b)
    assert all(torch.equal(v, b[k]) for k, v in a.items())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reports', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    if args.output.exists():
        raise ValueError('Fresh audit output required')
    torch.set_num_threads(2)
    device = torch.device(args.device)
    audits = []
    for path in args.reports:
        r = json.loads(path.read_text()); c = r['config']
        reload = json.loads(path.with_stem(path.stem+'-reload').read_text())
        assert reload['source_report_sha256'] == digest(path)
        assert reload['records'] == r['records'] and reload['summary'] == r['summary']
        assert reload['all_queries_and_generations_exact'] and reload['piqa_scores_exact'] and reload['feedback_cleared']
        for key in ('core','bridge','policy','piqa'):
            assert digest(Path(c[key])) == r[f'{key}_sha256']
        assert digest(Path(c['data'])/'test.jsonl') == r['text_split_sha256']
        bridge = load_bridge(Path(c['core']), Path(c['bridge']), device)
        original = torch.load(c['policy'], map_location=device, weights_only=True)
        selected = random.Random(c['seed']).sample([x for x in read_split(Path(c['data']),'test')
                    if len(bridge.ids(' '+x['answer']))<=3], c['episodes']*8)
        piqa = random.Random(71000).sample([json.loads(s) for s in Path(c['piqa']).read_text().splitlines()],c['piqa_examples'])
        assert r['piqa_indices'] == [x['ind'] for x in piqa]
        assert not {normalized(x['ctx']) for x in piqa} & {normalized(x['question']) for x in selected}
        test = scenes(c['examples'],c['seed']*1000+3,'cpu','test')
        for episode, delivery in enumerate(r['deliveries']):
            assert episode == delivery['episode']
            source = feedback_scenes(c['seed']*1000+episode,'cpu')
            assert not set(source['board_code'].tolist()) & set(test['board_code'].tolist())
            assert delivery['text'] == [dict(id=x['id'],question=x['question'],answer=x['answer']) for x in selected[episode*8:(episode+1)*8]]
            for row in delivery['spatial']:
                i=row['index']
                assert row['question']==questions(source)[i]
                port=RemappedSpatialPort(source['images'][i],f'retention:{episode}:{i}',1,
                                          region_map=MAPS[1][0],precision_map=MAPS[1][1])
                assert row['preview']==port.preview().tolist()
                packet=port.observe(torch.tensor(row['query']))
                assert row['values']==packet.values.tolist() and row['region']==list(packet.region)
                assert row['fine']==packet.fine and row['version']==1
                assert row['returned_scalars']==16+packet.returned_scalars
                ids=packet.values[:4].mean((1,2)) if packet.fine else packet.values[:4]
                sufficient=int(ids.argmax())==int(source['target'][i]) and (packet.fine or source['task'][i]==0)
                assert row['sufficient']==bool(sufficient)
                if sufficient:
                    v=packet.values
                    bit=(int(v[4,0,0]>0) if packet.fine else int(v[4]>0)) if source['task'][i]==0 else int(v[5,0,0]<0)
                    assert row['feedback_answer']==('one' if bit else 'zero')
                else:
                    assert 'feedback_answer' not in row
        checkpoints={}
        for record in r['records']:
            episode,mode,stage=record['episode'],record['mode'],record['stage']
            cp=torch.load(record['saved_session'],map_location=device,weights_only=True)
            checkpoints[episode,mode,stage]=cp
            assert cp['query_version']==1 and cp['core_sha256']==r['core_sha256']
            assert cp['replay_capacity']==12
            expected=[]
            if stage!='initial':
                for row in r['deliveries'][episode]['spatial']:
                    if row['sufficient']:
                        expected.append(dict(question=json.dumps(['spatial_signal',row['source_id'],row['question']],ensure_ascii=False),
                                             answer=row['feedback_answer'],version=1))
            if stage in ('after_text','after_reward_refresh'):
                expected += [dict(question=x['question'],answer=x['answer'],version=1) for x in r['deliveries'][episode]['text']]
            assert cp['observed']==expected
            assert cp['updates']==record['content_updates']==len(expected)*20
            assert all(int(v['step'])==cp['updates'] for v in cp['optimizer']['state'].values())
            assert cp['query_updates']==record['query_updates']==600+(c['refresh_steps'] if stage=='after_reward_refresh' else 0)
            if stage!='after_reward_refresh':
                same_parameters(cp['query_adapter'],original['query_adapter'])
            for value in cp['feedback'].values():
                if value.get('modality')=='spatial_signal':
                    assert mode=='packet_replay'
                    row=next(x for x in r['deliveries'][episode]['spatial'] if x['source_id']==value['source_id'])
                    assert value['values'].cpu().tolist()==row['values'] and value['preview'].cpu().tolist()==row['preview']
                    assert 'images' not in value and 'hidden' not in value
            spatial=record['probe']['spatial']
            for row in spatial:
                i=row['index']
                assert row['board_code']==int(test['board_code'][i]) and row['location']==int(test['location'][i])
                assert row['label']==('one' if test['labels'][i] else 'zero')
                port=RemappedSpatialPort(test['images'][i],f'query-test:{i}',1,MAPS[1][0],MAPS[1][1])
                packet=port.observe(torch.tensor(row['query']))
                assert row['selected']==MAPS[1][0][int(packet.query[:4].argmax())]
                assert row['fine']==packet.fine and row['region']==list(packet.region)
                assert row['returned_scalars']==16+packet.returned_scalars
                assert row['correct']==(row['answer']==row['label'])
                assert row['answer']==bridge.core.text_tokenizer.decode(row['tokens']).strip()
            m=record['probe']['metrics']
            assert m['spatial_accuracy']==sum(x['correct'] for x in spatial)/len(spatial)
            assert m['region_accuracy']==sum(x['selected']==x['location'] for x in spatial)/len(spatial)
            assert m['precision_accuracy']==sum(int(x['fine'])==x['task'] for x in spatial)/len(spatial)
            for variant in ('exact','wrapped'):
                text=[x for x in record['probe']['text'] if x['variant']==variant]
                assert [(x['id'],x['question'],x['label']) for x in text]==[(x['id'],x['question'],x['answer']) for x in r['deliveries'][episode]['text']]
                assert all(x['correct']==(normalized(x['answer'])==normalized(x['label'])) for x in text)
                assert m[f'text_{variant}']==sum(x['correct'] for x in text)/len(text)
            cs=record['commonsense']
            assert [(x['ind'],x['label']) for x in cs['records']]==[(x['ind'],x['label']) for x in piqa]
            for key in ('sum','token','byte'):
                assert all(x['predictions'][key]==max(range(2),key=lambda i:x['scores'][i][key]) for x in cs['records'])
                assert cs['metrics'][key]==sum(x['predictions'][key]==x['label'] for x in cs['records'])/len(piqa)
        for episode in range(c['episodes']):
            for stage in ('initial','warmup','after_text','after_reward_refresh'):
                a,b=[checkpoints[episode,mode,stage] for mode in ('text_replay','packet_replay')]
                assert a['observed']==b['observed'] and a['updates']==b['updates']
                same_parameters(a['query_adapter'],b['query_adapter'])
                if stage in ('initial','warmup'):
                    same_parameters(a['adapter'],b['adapter'])
            a=checkpoints[episode,'text_replay','after_text'];b=checkpoints[episode,'packet_replay','after_text']
            trajectories=[x['trajectory'] for x in r['refreshes'] if x['episode']==episode]
            assert trajectories[0]==trajectories[1]
            for mode in ('text_replay','packet_replay'):
                pre,post=[checkpoints[episode,mode,s] for s in ('after_text','after_reward_refresh')]
                same_parameters(pre['adapter'],post['adapter'])
            # Re-run one copy of each identical on-policy refresh trajectory.
            saved=next(x['saved_session'] for x in r['records'] if x['episode']==episode and x['mode']=='text_replay' and x['stage']=='after_text')
            session=BanditQuerySession.load(bridge,saved,r['core_sha256'])
            for step,trajectory in enumerate(trajectories[0]):
                assert trajectory['seed']==c['seed']*100000+episode*1000+step
                source=scenes(32,trajectory['seed'],'cpu','train')
                assert not set(source['board_code'].tolist()) & set(test['board_code'].tolist())
                trial=session.sample_query(preview_batch(source['images']).to(device),questions(source))
                assert trial.base.tolist()==trajectory['base'] and trial.slots.tolist()==trajectory['slots']
                assert [p.tolist() for p in trial.probabilities]==trajectory['probabilities']
                rewards=[]
                for i,slots in enumerate(trajectory['slots']):
                    packet=RemappedSpatialPort(source['images'][i],'audit',1,MAPS[1][0],MAPS[1][1]).observe(spatial_query(*slots))
                    logged=trajectory['packets'][i]
                    assert packet.values.tolist()==logged['values'] and list(packet.region)==logged['region']
                    ids=packet.values[:4].mean((1,2)) if packet.fine else packet.values[:4]
                    success=int(ids.argmax())==int(source['target'][i]) and (packet.fine or source['task'][i]==0)
                    cost=16+packet.returned_scalars
                    assert logged['sufficient']==bool(success) and logged['returned_scalars']==cost
                    rewards.append(float(success)-.15*cost/112)
                assert rewards==trajectory['rewards']
                assert session.observe_rewards(trial,rewards)==trajectory['update']
            same_parameters(session.query_adapter.state_dict(),checkpoints[episode,'text_replay','after_reward_refresh']['query_adapter'])
        assert summarize(r['records'])==r['summary']
        audits.append({'report':str(path),'stages':len(r['records']),
                       'spatial_and_text_generations':sum(len(x['probe']['spatial'])+len(x['probe']['text']) for x in r['records']),
                       'piqa_choice_scores':len(r['records'])*c['piqa_examples']*2,
                       'query_refresh_steps_replayed':c['episodes']*c['refresh_steps'],
                       'query_and_content_update_isolation':True,'same_feedback_and_content_step_counts':True,
                       'reload_queries_generations_and_piqa_exact':True})
    args.output.write_text(json.dumps({'passed':True,'audits':audits,
       'limitation':'All recorded refreshes reconstructed; one copy replayed per equal-arm pair. Content optimizer updates not fully replayed; benchmark scoring reloaded independently. Repeated PIQA sample and feedback-trained SciQ do not establish normal commonsense.'},indent=2)+'\n')
    print(args.output.read_text())


if __name__=='__main__':
    main()
