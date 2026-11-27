"""Verify expanded FineWeb documents and every frozen-tokenizer cache entry.

This checks exact truncated-text identities, not semantic decontamination or
whether a remotely declared source revision is authentic.
"""
import argparse
import hashlib
from itertools import zip_longest
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from ai.train_semantics import digest


def audit(data, cache):
    source = json.loads((data / 'metadata.json').read_text())
    metadata = json.loads((cache / 'metadata.json').read_text())
    assert Path(metadata['source_data']).resolve() == data.resolve()
    assert metadata['tokenizer_fit_split'] == 'reused_frozen'
    tokenizer_path = cache / 'tokenizer.json'
    assert digest(tokenizer_path) == metadata['tokenizer_sha256']
    assert digest(Path(metadata['reused_tokenizer'])) == metadata['tokenizer_sha256']
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    assert tokenizer.get_vocab_size() == metadata['vocab_size']
    assert tokenizer.token_to_id('[EOS]') == metadata['eos']
    limit = source['limits']['max_document_bytes']
    exclusions = set()
    for name, expected in source['exclusion_sha256'].items():
        path = Path(name)
        assert digest(path) == expected
        with path.open() as handle:
            for line in handle:
                text = json.loads(line)['text'].encode()[:limit].decode(errors='ignore')
                exclusions.add(hashlib.sha256(text.encode()).hexdigest())
    seen, reports = set(), {}
    for split in ('train', 'validation'):
        raw = data / f'{split}.jsonl'
        encoded = cache / f'{split}.pt'
        assert digest(raw) == metadata['source_sha256'][raw.name]
        documents = torch.load(encoded, map_location='cpu', weights_only=True)
        count = raw_bytes = tokens = 0
        trace = hashlib.sha256()
        with raw.open() as handle:
            for line, tensor in zip_longest(handle, documents):
                assert line is not None and tensor is not None, 'Document count mismatch'
                row = json.loads(line)
                text = row['text']
                identity = hashlib.sha256(text.encode()).hexdigest()
                assert identity == row['sha256']
                assert identity not in seen and identity not in exclusions
                seen.add(identity)
                assert len(text.encode()) <= limit
                expected_split = 'validation' if int(identity[:8], 16) % 10 == 0 else 'train'
                assert expected_split == split
                expected = tokenizer.encode(text).ids + [metadata['eos']]
                assert tensor.ndim == 1 and tensor.dtype == torch.int32
                assert tensor.tolist() == expected, 'Token cache differs from source text'
                assert min(expected) >= 0 and max(expected) < metadata['vocab_size']
                count += 1
                raw_bytes += len(text.encode())
                tokens += len(expected)
                trace.update((identity + '\n').encode())
                if count % 10000 == 0:
                    print(json.dumps({'split': split, 'verified_documents': count}), flush=True)
        assert count == source['counts'][split]
        assert metadata['splits'][split] == dict(documents=count, raw_bytes=raw_bytes, tokens=tokens)
        reports[split] = dict(documents=count, raw_bytes=raw_bytes, tokens=tokens,
            source_sha256=digest(raw), cache_sha256=digest(encoded), ordered_text_sha256=trace.hexdigest())
        del documents
    assert sum(r['raw_bytes'] for r in reports.values()) == source['text_bytes']
    return {'passed': True, 'data': str(data), 'cache': str(cache),
        'source_metadata_sha256': digest(data / 'metadata.json'),
        'cache_metadata_sha256': digest(cache / 'metadata.json'),
        'tokenizer_sha256': digest(tokenizer_path), 'excluded_text_identities': len(exclusions),
        'declared_source': {k: source[k] for k in ('dataset', 'revision', 'data_file')},
        'splits': reports,
        'scope': 'Every stored truncated-text hash, document-level split, exact uniqueness/exclusions, frozen tokenizer bytes and every token/EOS checked. No semantic or substring benchmark decontamination; source revision is the preparation declaration.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Fresh audit output required')
    torch.set_num_threads(2)
    report = audit(args.data, args.cache)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(args.output.read_text())


if __name__ == '__main__':
    main()
