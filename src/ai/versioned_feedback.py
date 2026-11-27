"""Run/audit causal source-version observations with explicit SciQ span feedback."""

import argparse
import json
from pathlib import Path
import random
import re

import torch

from .generate import load_core
from .online_facts import FactSession
from .precision_observer import load_policy as load_detail
from .qa import normalized, read_split
from .semantic_observer import device_for, support_identity
from .span_reader import load_reader
from .text_cache import load_policy as load_eviction
from .token_observer import load_query
from .train_semantics import digest
from .versioned_observer import VerifiedFeedback, VersionedFactPipeline
from .window_observer import load_window
from .equivalence_query import load_scope_query
from .provenance_scope import ProvenanceScope


def components(args):
    device = device_for(args.device)
    core = load_core(args.core, device).requires_grad_(False)
    query, tokenizer, q = load_query(args.query, device)
    reader, _, r = load_reader(args.reader, device)
    eviction, e = load_eviction(args.eviction, device)
    hashes = {name: digest(getattr(args, name)) for name in ("core", "query", "reader", "eviction")}
    if q["hashes"]["core"] != hashes["core"] or e["query_sha256"] != hashes["query"] or e["query_hashes"] != q["hashes"]:
        raise ValueError("Core/query/eviction provenance differs")
    detail, d, coarse_limit = None, None, 64
    region, stride = None, 32
    if getattr(args, 'region', None):
        region, rt, rc = load_window(args.region, device)
        hashes['region'] = digest(args.region)
        if (rc['initial_query_sha256'] != hashes['query'] or rc['hashes'] != q['hashes']
                or rc['limits'] != r['limits'] or rt.to_str() != tokenizer.to_str()):
            raise ValueError('Region/query/reader provenance differs')
        coarse_limit, stride = rc['window'], rc['stride']
    if args.precision_policy:
        detail, d = load_detail(args.precision_policy, device)
        hashes["precision_policy"] = digest(args.precision_policy)
        metadata = d["metadata"]
        if metadata["observer_sha256"] != hashes["query"] or metadata["reader_sha256"] != hashes["reader"]:
            raise ValueError("Precision query/reader provenance differs")
        if region is not None:
            if (metadata.get('region_sha256') != hashes['region'] or metadata.get('window') != coarse_limit
                    or metadata.get('stride') != stride):
                raise ValueError('Precision region provenance differs')
        else:
            coarse_limit = metadata["coarse_limit"]
    scope_query, scope_calibration = None, None
    if bool(getattr(args, 'scope_query', None)) != bool(getattr(args, 'scope_calibration', None)):
        raise ValueError('Scope query and calibration must be supplied together')
    if getattr(args, 'scope_query', None):
        scope_query, st, sc = load_scope_query(args.scope_query, device)
        scope_calibration = json.loads(args.scope_calibration.read_text())
        hashes['scope_query'] = digest(args.scope_query)
        hashes['scope_calibration'] = digest(args.scope_calibration)
        if (sc['hashes']['core'] != hashes['core'] or st.to_str() != tokenizer.to_str()
                or scope_calibration['query_sha256'] != hashes['scope_query']
                or scope_calibration['core_sha256'] != hashes['core']
                or scope_calibration['development_sha256'] != digest(args.data / 'development.jsonl')
                or scope_calibration['max_question'] != q['limits']['max_question']):
            raise ValueError('Scope calibration/query provenance differs')
    modules = ((core, query, reader, eviction) + ((detail,) if detail is not None else ())
               + ((region,) if region is not None else ()) + ((scope_query,) if scope_query is not None else ()))
    before = [{k: v.detach().cpu().clone() for k, v in m.state_dict().items()} for m in modules]
    def factory(seed):
        session = FactSession(core, kind=getattr(args, "adapter_kind", "hidden"), rank=32, steps=args.steps,
                              seed=seed, replay_capacity=args.replay_capacity,
                              consolidation_weight=getattr(args, "consolidation_weight", 0.),
                              consolidation_decay=getattr(args, "consolidation_decay", .95))
        return VersionedFactPipeline(query, tokenizer, q, reader, r, eviction, session, hashes["core"],
                                     args.capacity, args.strategy, coarse_limit, detail, d,
                                     getattr(args, "refresh_forgotten", False), region, stride,
                                     ProvenanceScope(scope_query, tokenizer, scope_calibration['selected']['threshold'],
                                                     scope_calibration['max_question']) if scope_query is not None else None)
    return factory, tokenizer, r, hashes, modules, before


def unchanged(modules, before):
    return all(all(torch.equal(state[k], v.detach().cpu()) for k, v in module.state_dict().items())
               for module, state in zip(modules, before, strict=True))


def snapshots(pipeline, rows, targets):
    return [{"id": row["id"], "question": row["question"], "variant": variant, "target": target,
             **pipeline.generate(row["question"], variant)}
            for row, target in zip(rows, targets, strict=True) for variant in ("exact", "wrapped")]


def summarize(records):
    exact = [r for r in records if r.get("variant", "exact") == "exact"]
    current = [r for r in exact if r["status"] == "current"]
    return {"questions": len(exact), "current_questions": len(current),
            "exact_match_all": sum(normalized(r["answer"]) == normalized(r["target"]) for r in exact) / len(exact),
            "exact_match_current": sum(normalized(r["answer"]) == normalized(r["target"]) for r in current) / len(current) if current else None,
            "pending_questions": sum(r["status"] == "needs_observation" for r in exact)}


def evaluate(args):
    if args.output.exists() or args.sessions_output.exists():
        raise ValueError("New report and session paths required")
    factory, tokenizer, reader, hashes, modules, before = components(args)
    eligible = []
    split = getattr(args, "split", "validation")
    split_rows = read_split(args.data, split)
    if split == 'test':
        heldout = {support_identity(row['support']) for row in split_rows if row['support'].strip()}
        for previous_split in ('train', 'development', 'validation'):
            previous = {support_identity(row['support']) for row in read_split(args.data, previous_split)
                        if row['support'].strip()}
            if heldout & previous:
                raise ValueError('Test sources overlap previous training/evaluation sources')
    for row in split_rows:
        match = re.search(re.escape(row["answer"]), row["support"], re.IGNORECASE)
        if not match:
            continue
        encoding = tokenizer.encode(row["support"])
        encoding.truncate(reader["limits"]["max_support"])
        if encoding.ids and match.end() <= max(b for _, b in encoding.offsets):
            eligible.append((row, match.start(), match.end()))
    chosen = random.Random(args.seed).sample(eligible, args.episodes * (args.facts + 2))
    args.sessions_output.mkdir(parents=True)
    records, totals = [], {"acquisition": [], "retention": [], "correction": [], "unobserved": []}
    for episode in range(args.episodes):
        facts = chosen[episode * (args.facts + 2):episode * (args.facts + 2) + args.facts]
        unobserved = [x[0] for x in chosen[episode * (args.facts + 2) + args.facts:(episode + 1) * (args.facts + 2)]]
        pipeline = factory(args.adapter_seed)
        rows, targets = [x[0] for x in facts], [x[0]["answer"] for x in facts]
        for i, (row, start, end) in enumerate(facts):
            source_id = f"{episode}:{row['source_id']}:{i}"
            pipeline.publish(source_id, 1, i + 1, row["support"],
                             [VerifiedFeedback(row["question"], row["support"][start:end], start, end)])
        acquisition = []
        for i, row in enumerate(rows):
            result = pipeline.observe_and_learn(row["question"], fine=not getattr(args, 'coarse', False))
            acquisition.append({"id": row["id"], "question": row["question"], "target": row["answer"], **result})
        retained = snapshots(pipeline, rows, targets)
        # Natural query revisits exercise cache eviction and avoid duplicate updates.
        revisit = [pipeline.observe_and_learn(row["question"], fine=not getattr(args, 'coarse', False)) for row in rows]
        after_revisit = snapshots(pipeline, rows, targets)
        row, start, end = facts[0]
        source_id = f"{episode}:{row['source_id']}:0"
        corrected = row["distractors"][0]
        updated_text = row["support"][:start] + corrected + row["support"][end:]
        known_before = row["question"] in pipeline.provenance
        raw_before = pipeline.session.generate(row["question"])
        pipeline.publish(source_id, 2, args.facts + 1, updated_text,
                         [] if getattr(args, "withhold_correction_feedback", False) else
                         [VerifiedFeedback(row["question"], corrected, start, start + len(corrected))])
        stale = pipeline.generate(row["question"])
        if known_before:
            assert stale["status"] == "needs_observation" and not stale["answer"]
            assert row["question"] not in pipeline.session.feedback
        first_recheck = pipeline.observe_and_learn(row["question"], fine=False)
        second_recheck = pipeline.observe_and_learn(row["question"], fine=True)
        without_feedback, delivered_later = None, None
        if getattr(args, "withhold_correction_feedback", False):
            without_feedback = pipeline.generate(row["question"])
            assert first_recheck["updates"] == second_recheck["updates"] == 0
            if known_before:
                assert without_feedback["status"] == "needs_observation" and not without_feedback["answer"]
            pipeline.publish(source_id, 3, args.facts + 2, updated_text,
                             [VerifiedFeedback(row["question"], corrected, start, start + len(corrected))])
            delivered_later = pipeline.observe_and_learn(row["question"], fine=True)
        final_targets = [corrected, *targets[1:]]
        final = snapshots(pipeline, rows, final_targets)
        unobserved_records = snapshots(pipeline, unobserved, [r["answer"] for r in unobserved])
        # Superseded versions must fail after both cache and replay traffic.
        try:
            pipeline.publish(source_id, 1, args.facts + 3, row["support"])
        except ValueError:
            old_rejected = True
        else:
            raise AssertionError("Old source version accepted")
        saved = args.sessions_output / str(episode)
        pipeline.save(saved, hashes["core"], hashes)
        reader_tokens = sum(r["reader_evidence_tokens"] for r in [*acquisition, *revisit, first_recheck, second_recheck,
                                                                *([delivered_later] if delivered_later else [])])
        deliveries = pipeline.source.read_log
        assert all(event["version"] == 1 or (event["source_id"] == source_id and event["version"] in (2, 3)) for event in deliveries)
        assert sum(e["tokens"] for e in pipeline.archive.read_log) == sum(e["external_tokens"] for e in deliveries)
        assert reader_tokens == sum(e["tokens"] for e in deliveries)
        assert len(pipeline.source.packets) <= args.capacity and len(pipeline.session.feedback) <= args.replay_capacity
        seen, recoveries = set(), 0
        for event in deliveries:
            key = (event["source_id"], event["version"])
            recoveries += int(key in seen and not event["cache_hit"])
            seen.add(key)
        record = {"episode": episode, "acquisition": acquisition, "retained": retained, "final": final,
                  "unobserved": unobserved_records, "revisits": revisit, "stale_before_observation": stale,
                  "after_revisit": after_revisit, "without_correction_feedback": without_feedback,
                  "delayed_feedback_observation": delivered_later,
                  "raw_adapter_before_update": raw_before, "corrected_source_id": source_id,
                  "known_before_update": known_before, "old_source_version_rejected": old_rejected,
                  "first_recheck": first_recheck, "second_recheck": second_recheck,
                  "reader_evidence_tokens": reader_tokens, "external_tokens": sum(e["external_tokens"] for e in deliveries),
                  "observations": len(deliveries), "cache_hits": sum(e["cache_hit"] for e in deliveries),
                  "repeat_external_reads": recoveries, "deliveries": deliveries,
                  "updates": pipeline.session.updates, "saved_session": str(saved)}
        record['document_index_tokens'] = pipeline.archive.document_index_tokens
        record['region_index_tokens'] = pipeline.archive.region_index_tokens
        records.append(record)
        totals["acquisition"].extend(acquisition)
        totals["retention"].extend(retained)
        totals["correction"].extend(final)
        totals["unobserved"].extend(unobserved_records)
        print(json.dumps({"episode": episode, "acquisition": summarize(acquisition), "final": summarize(final),
                          "known_before_update": known_before, "updates": pipeline.session.updates}), flush=True)
    assert unchanged(modules, before), "Shared inference modules changed"
    report = {"measurements": {phase: summarize(values) for phase, values in totals.items()},
              "shared_parameters_unchanged": True, "component_hashes": hashes,
              "feedback_split": split, "feedback_split_sha256": digest(args.data / f"{split}.jsonl"),
              "eligible_rows": len(eligible),
              "records": records, "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "limitation": "Explicit verified answer-span feedback on selected SciQ supports from the declared feedback_split; synthetic correction, exact-question version gating. Not autonomous trusted supervision, commonsense, semantic unlearning or multimodal evidence. Index/history/feedback audit are not bounded. Repeat external reads include precision upgrades as well as eviction."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["measurements"], indent=2), flush=True)


def audit(args):
    if args.output.exists(): raise ValueError("New audit report required")
    original = json.loads(args.audit_report.read_text())
    config = original["config"]
    # Reload the original exact component/config paths, not current CLI defaults.
    restored_args = argparse.Namespace(**config)
    for name in ("core", "query", "reader", "eviction", "data", "sessions_output"):
        setattr(restored_args, name, Path(getattr(restored_args, name)))
    restored_args.precision_policy = Path(config["precision_policy"]) if config["precision_policy"] else None
    restored_args.region = Path(config['region']) if config.get('region') else None
    for name in ('scope_query', 'scope_calibration'):
        setattr(restored_args, name, Path(config[name]) if config.get(name) else None)
    factory, _, _, hashes, modules, before = components(restored_args)
    split = original.get("feedback_split", "validation")
    split_hash = original.get("feedback_split_sha256", original.get("validation_sha256"))
    if hashes != original["component_hashes"] or digest(restored_args.data / f"{split}.jsonl") != split_hash:
        raise ValueError("Original component/data sources changed")
    checked = 0
    for record in original["records"]:
        pipeline = factory(restored_args.adapter_seed)
        pipeline.restore(Path(record["saved_session"]), hashes["core"], hashes)
        for expected in [*record["final"], *record["unobserved"]]:
            actual = pipeline.generate(expected["question"], expected["variant"])
            for key, value in actual.items():
                assert expected[key] == value, (record["episode"], expected["id"], key)
            checked += 1
        assert pipeline.session.updates == record["updates"]
    assert unchanged(modules, before)
    result = {"original_report_sha256": digest(args.audit_report), "component_hashes": hashes,
              "generation_probes": checked, "all_outputs_identical": True, "shared_parameters_unchanged": True,
              "limitation": "Independent process reload; source versions and adapter persist, payload cache and eviction recurrence restart cold. No claim of identical observation-budget trajectory after restart."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path, default=Path("runs/edu-qa/checkpoint.pt"))
    parser.add_argument("--query", type=Path, default=Path("runs/token-query-seed42/checkpoint.pt"))
    parser.add_argument("--reader", type=Path, default=Path("runs/span-edu-pilot/checkpoint.pt"))
    parser.add_argument("--eviction", type=Path, default=Path("runs/text-cache-seed42/checkpoint.pt"))
    parser.add_argument("--precision-policy", type=Path)
    parser.add_argument('--region', type=Path, help='Optional trained LSTM region query')
    parser.add_argument('--coarse', action='store_true', help='Use short reads for acquisition/revisit without a precision policy')
    parser.add_argument('--scope-query', type=Path, help='Optional frozen provenance equivalence query')
    parser.add_argument('--scope-calibration', type=Path, help='Development-only fixed provenance threshold')
    parser.add_argument("--data", type=Path, default=Path("data/sciq"))
    parser.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sessions-output", type=Path)
    parser.add_argument("--audit-report", type=Path)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--facts", type=int, default=8)
    parser.add_argument("--capacity", type=int, default=2)
    parser.add_argument("--replay-capacity", type=int, default=8)
    parser.add_argument("--strategy", choices=("learned", "lru", "fifo"), default="learned")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=9001)
    parser.add_argument("--adapter-seed", type=int, default=42)
    parser.add_argument("--adapter-kind", choices=("hidden", "frozen", "recurrent"), default="hidden")
    parser.add_argument("--refresh-forgotten", action="store_true", help="Relearn mismatched delivered same-version feedback after replay eviction")
    parser.add_argument("--consolidation-weight", type=float, default=0., help="Online synaptic-importance regularization, disabled at zero")
    parser.add_argument("--consolidation-decay", type=float, default=.95)
    parser.add_argument("--withhold-correction-feedback", action="store_true", help="Observe an unannotated correction before publishing verified feedback in a later version")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if min(args.episodes, args.facts, args.capacity, args.replay_capacity, args.steps) < 1:
        parser.error("Positive counts required")
    if args.audit_report:
        audit(args)
    else:
        if args.sessions_output is None: parser.error("--sessions-output required for a new experiment")
        evaluate(args)


if __name__ == "__main__": main()
