"""Create a fresh document corpus excluding all matches in a bound scan.

This is a data-preparation operation. It never changes an existing corpus,
checkpoint, benchmark or score. Rescan the output before calling it filtered.
"""
import argparse
import json
from pathlib import Path

from ai.train_semantics import digest


def filter_corpus(scan_path, output):
    if output.exists():
        raise ValueError('Fresh filtered corpus required')
    scan = json.loads(scan_path.read_text())
    data = Path(scan['data'])
    for path, expected in scan['protected_sha256'].items():
        assert digest(Path(path)) == expected
    for split, item in scan['splits'].items():
        assert digest(data / f'{split}.jsonl') == item['source_sha256']
    source_path = data / 'metadata.json'
    metadata = json.loads(source_path.read_text())
    parent_sha = digest(source_path)
    counts, removed, total_bytes = {}, {}, 0
    output.mkdir(parents=True)
    for split in ('train', 'validation'):
        item = scan['splits'][split]
        matches = {m['line']: m['text_sha256'] for m in item['matches']}
        assert len(matches) == item['matching_documents']
        kept = dropped = seen = 0
        with (data / f'{split}.jsonl').open() as source, (output / f'{split}.jsonl').open('w') as target:
            for seen, line in enumerate(source, 1):
                row = json.loads(line)
                if seen in matches:
                    assert row['sha256'] == matches[seen]
                    dropped += 1
                else:
                    target.write(line)
                    kept += 1
                    total_bytes += len(row['text'].encode())
        assert seen == item['documents'] and dropped == len(matches) and kept > 0
        assert digest(data / f'{split}.jsonl') == item['source_sha256']
        counts[split], removed[split] = kept, dropped
    assert digest(source_path) == parent_sha
    metadata.update(counts=counts, text_bytes=total_bytes, overlap_filter={
        'parent_data': str(data), 'parent_metadata_sha256': parent_sha,
        'scan': str(scan_path), 'scan_sha256': digest(scan_path),
        'ngram_words': scan['ngram_words'], 'normalization': scan['normalization'],
        'removed_documents': removed,
        'scope': 'Conservative exact normalized word-ngram exclusion, including common phrases. Does not establish semantic or short-text decontamination.'})
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(filter_corpus(args.scan, args.output), indent=2))


if __name__ == '__main__':
    main()
