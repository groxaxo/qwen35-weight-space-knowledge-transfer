#!/usr/bin/env python3
"""Select unused WikiText training articles for preservation fitting.

Only the official train parquet, existing nonsealed validation file, and the
precommitted generic manifest are read. The sealed test file is never opened.
"""
from pathlib import Path
import hashlib
import json
import re
import sys
import unicodedata
import urllib.parse

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'.deps'))
import pyarrow.parquet as pq

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def norm(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())

def main():
    out = ROOT/'data/generic_fit.jsonl'
    manifest_out = ROOT/'data/generic_fit_manifest.json'
    if out.exists() or manifest_out.exists():
        raise FileExistsError('Refusing to replace registered fitting text')
    protocol = json.loads((ROOT/'refinement_protocol.json').read_text())
    manifest = json.loads((ROOT/'data/generic_manifest.json').read_text())
    source = ROOT/'source/wikitext/train.parquet'
    if sha(source) != manifest['source_files']['train']['sha256']:
        raise RuntimeError('Pinned official training source changed')
    validation = [json.loads(line) for line in (ROOT/'data/generic_validation.jsonl').read_text().splitlines()]
    reserved_articles = {article for entry in manifest['files'].values() for article in entry['articles']}
    reserved_texts = {norm(row['text']) for row in validation}
    subjects = [json.loads(line)['subject'] for line in (ROOT/'data/source_provenance.jsonl').read_text().splitlines()]
    subject_pattern = re.compile(r'(?<!\w)(?:' + '|'.join(re.escape(norm(s)) for s in sorted(subjects, key=len, reverse=True)) + r')(?!\w)')
    rows = pq.read_table(source, columns=['text'])['text'].to_pylist()
    chosen, articles, seen = [], set(), set()
    title = None
    for index, original in enumerate(rows):
        text = original.strip()
        if (re.match(r'^=\s+[^=].*?\s+=$', text)
                and (index == 0 or not rows[index-1].strip())
                and (index+1 == len(rows) or not rows[index+1].strip())):
            title = text.strip('= ')
        if len(text.split()) < 40 or text.startswith('=') or not title:
            continue
        key = norm(text)
        if (title in reserved_articles or title in articles or key in reserved_texts
                or key in seen or subject_pattern.search(key)):
            continue
        chosen.append({'id': f'wikitext2_fit_train_{index:05d}', 'text': text,
                       'source_split': 'train', 'source_row': index,
                       'source_article': title,
                       'source_article_lookup_url': 'https://en.wikipedia.org/w/index.php?search=' + urllib.parse.quote(title.replace(' @-@ ', '-')),
                       'source_text_sha256': hashlib.sha256(original.encode()).hexdigest(),
                       'text_sha256': hashlib.sha256(text.encode()).hexdigest(),
                       'word_count': len(text.split())})
        articles.add(title); seen.add(key)
        if len(chosen) == protocol['generic_fit_paragraphs']:
            break
    assert len(chosen) == protocol['generic_fit_paragraphs'] == len(articles)
    assert not articles & reserved_articles
    assert not seen & reserved_texts
    out.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in chosen))
    result = {'schema_version': 1, 'complete': True, 'role': 'preservation fitting only',
              'repository': manifest['repository'], 'revision': manifest['revision'],
              'source_url': manifest['source_files']['train']['url'], 'source_sha256': sha(source),
              'file': 'data/generic_fit.jsonl', 'sha256': sha(out), 'paragraphs': len(chosen),
              'distinct_articles': len(articles), 'articles': sorted(articles),
              'reserved_article_count': len(reserved_articles),
              'article_overlap_with_both_registered_probes': 0,
              'sealed_test_file_opened': False,
              'exclusion_method': 'Article identities from precommitted generic manifest; no sealed paragraph content read. Exact normalized validation-text duplicates and all1,344 factual subjects excluded.',
              'generic_manifest_sha256': sha(ROOT/'data/generic_manifest.json'),
              'validation_sha256': sha(ROOT/'data/generic_validation.jsonl'),
              'source_provenance_sha256': sha(ROOT/'data/source_provenance.jsonl'),
              'protocol_sha256': sha(ROOT/'refinement_protocol.json'),
              'builder_sha256': sha(Path(__file__)), 'license': manifest['license']}
    manifest_out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({key:result[key] for key in ('file','sha256','paragraphs','distinct_articles','article_overlap_with_both_registered_probes','sealed_test_file_opened')}))

if __name__ == '__main__':
    main()
