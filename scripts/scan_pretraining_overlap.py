"""Find exact normalized word n-grams shared with protected evaluation text.

Labels are never read. A match is a conservative contamination signal, not
proof the model memorized an answer. Absence of matches is not semantic safety.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import unicodedata

from ai.train_semantics import digest


def words(text):
    return re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold())


def fields(row):
    for key in ('question', 'support', 'ctx'):
        value = row.get(key)
        if isinstance(value, str):
            yield key, value
    for index, value in enumerate(row.get('endings', [])):
        if isinstance(value, str):
            yield f'ending:{index}', value


def build_index(sources, size):
    index, counts = {}, Counter()
    for path in sources:
        with path.open() as handle:
            for line_number, line in enumerate(handle, 1):
                for field, text in fields(json.loads(line)):
                    tokens = words(text)
                    counts['fields'] += 1
                    counts['fields_shorter_than_ngram'] += int(len(tokens) < size)
                    for offset in range(len(tokens) - size + 1):
                        chunk = tuple(tokens[offset:offset + size])
                        index.setdefault(chunk, dict(path=str(path), line=line_number,
                                                     field=field, word_offset=offset))
    return index, dict(counts)


def first_match(text, index, size):
    tokens = words(text)
    for offset in range(len(tokens) - size + 1):
        chunk = tuple(tokens[offset:offset + size])
        if chunk in index:
            return {'word_offset': offset, 'ngram': ' '.join(chunk), 'protected': index[chunk]}
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--source', type=Path, action='append', required=True)
    parser.add_argument('--ngram', type=int, default=13)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.ngram < 1:
        raise ValueError('Fresh report and positive ngram size required')
    sources = {str(p): digest(p) for p in args.source}
    index, counts = build_index(args.source, args.ngram)
    reports = {}
    for split in ('train', 'validation'):
        path = args.data / f'{split}.jsonl'
        initial_hash = digest(path)
        matches = []
        count = 0
        with path.open() as handle:
            for count, line in enumerate(handle, 1):
                row = json.loads(line)
                match = first_match(row['text'], index, args.ngram)
                if match is not None:
                    matches.append(dict(line=count, text_sha256=row['sha256'], match=match))
                if count % 10000 == 0:
                    print(json.dumps({'split': split, 'documents': count, 'matched': len(matches)}), flush=True)
        assert digest(path) == initial_hash, 'Corpus changed during scan'
        reports[split] = dict(source_sha256=initial_hash, documents=count,
                              matching_documents=len(matches), matches=matches)
    assert all(digest(Path(p)) == sha for p, sha in sources.items())
    report = dict(data=str(args.data), ngram_words=args.ngram, normalization='Unicode NFKC + casefold + Unicode word tokens',
        protected_sha256=sources, protected_fields=counts, unique_ngrams=len(index), splits=reports,
        scope='First matching ngram per document; question/support/context/all candidates, never labels. Short fields are not covered; no semantic or paraphrase decontamination proof. No documents or models changed.')
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'report': str(args.output), 'matches': {s: r['matching_documents'] for s, r in reports.items()}}))


if __name__ == '__main__':
    main()
