"""Recompute archived V26 grades and promotion figures on CPU."""
from pathlib import Path

from audit import audit_model
from common import read, sha
from confirm import NEW_SEED, summarize
from exact_tools import execute
from pilot import BUDGET, MODELS, build_cases, grade, report
from runtime import paired


EXPERIMENT = Path(__file__).resolve().parent
EVIDENCE = EXPERIMENT / 'evidence'


def main():
    for filename, fingerprint in read(EXPERIMENT/'evidence_manifest.json').items():
        if sha(EVIDENCE/filename) != fingerprint:
            raise ValueError(f'Archived file checksum differs: {filename}')
    cases = read(EVIDENCE/'cases.json')
    if cases != build_cases():
        raise ValueError('The published seed and generators did not reproduce the archived cases')
    outcomes = {}
    for model in MODELS:
        for mode in ('direct', 'calculation'):
            receipt = read(EVIDENCE/f'{model}.{mode}.json')
            for arm, rows in receipt['scores'].items():
                outcomes[model, arm] = rows
                for case, row in zip(cases, rows, strict=True):
                    action = execute(row['first']['text']) if arm != 'direct' else None
                    if grade(case, row['first'], row['followup'], action) != row:
                        raise ValueError(f'Grade replay failed for {model}/{arm}/{case["id"]}')
    if report(EVIDENCE, write=False) != read(EVIDENCE/'summary.json'):
        raise ValueError('Archived aggregate score or paired interval differs')
    audit = read(EVIDENCE/'audit.json')
    if (audit['cases_sha256'] != sha(EVIDENCE/'cases.json') or audit['max_generated_tokens'] != BUDGET
        or audit['models'] != {model: audit_model(model, cases, EVIDENCE) for model in MODELS}):
        raise ValueError('Archived token or tool audit differs')
    comparison = paired(outcomes['v21', 'exact'], outcomes['frozen', 'direct'])
    decision = read(EXPERIMENT/'promotion.json')
    if comparison != decision['paired_against_frozen_direct']:
        raise ValueError('The recorded promotion comparison differs')
    if (comparison['difference_pp'] >= decision['minimum_gain_pp'] and comparison['ci95_pp'][0] > 0) != decision['automatic_gate_passed']:
        raise ValueError('The recorded gate outcome differs')
    count = sum(map(len, outcomes.values()))
    task_count = len(cases)
    confirmation = EVIDENCE/'confirmation'
    if confirmation.is_dir():
        fresh = read(confirmation/'cases.json')
        if fresh != build_cases(NEW_SEED) or {r['id'] for r in cases} & {r['id'] for r in fresh}:
            raise ValueError('Confirmation case seed or independence differs')
        verdict = summarize(confirmation)
        if verdict != read(confirmation/'summary.json') or verdict != decision['independent_confirmation']:
            raise ValueError('The recorded confirmation or promotion outcome differs')
        count += sum(arm['n'] for arm in verdict['scores'].values())
        task_count += len(fresh)
    print(f'Verified {count} grades on {task_count} tasks, each within {BUDGET:,} generated tokens.')


if __name__ == '__main__':
    main()
