"""Independent 200-case gate check for the public V26 candidate."""
import argparse
from collections import Counter
import fcntl
from itertools import batched
from pathlib import Path

from certificate_prompt import prompt_for
from common import FAMILIES, MODEL_REV, read, save, sha
from exact_tools import DESCRIPTION, execute
from pilot import BUDGET, HERE, build_cases, followup_ids, generate_followups, grade, stage
from runtime import engine_for_student, generate, options, paired, prompt_ids


DIRECTORY = HERE/'run'/'confirmation'
ARMS = ('frozen_certificate', 'v21_exact')
NEW_SEED = 26092026
MINIMUM_PP = 5.0


def prepare(directory, historical=()):
    cases = build_cases(NEW_SEED)
    ids = {r['id'] for r in cases}
    for previous in [HERE/'evidence'/'cases.json', *historical]:
        if ids & {r['id'] for r in read(previous)}:
            raise ValueError(f'Confirmation overlaps {previous.name}')
    save(directory/'cases.json', cases, immutable=True)
    save(directory/'protocol.json', {
        'seed': NEW_SEED, 'n': len(cases), 'cases_sha256': sha(directory/'cases.json'), 'arms': ARMS,
        'max_generated_tokens_per_problem': BUDGET, 'primary_baseline': ARMS[0],
        'baseline_reason': 'Frozen 9B with the certificate prompt led the hard V25 pilot at 94/200.',
        'primary_candidate': ARMS[1], 'minimum_gain_pp': MINIMUM_PP,
        'require_positive_paired_lower_bound': True, 'decoding': 'greedy BF16',
    }, immutable=True)
    return cases


def evaluate(directory, arm):
    cases = prepare(directory)
    path = directory/f'{arm}.json'
    partial = path.with_suffix('.progress')
    if path.is_file():
        return
    if arm == ARMS[0]:
        model = 'frozen'
    else:
        model = 'v21'
    params, parent = options(model)
    signature = {'model_revision': MODEL_REV, 'arm': arm, 'maximum_tokens': BUDGET, **parent,
                 'cases_sha256': sha(directory/'cases.json'), 'runner_sha256': sha(Path(__file__)),
                 'protocol_sha256': sha(directory/'protocol.json')}
    results = read(partial) if partial.is_file() else {'inputs':signature, 'predictions':[]}
    records = results['predictions']
    if results['inputs'] != signature or [r['id'] for r in records] != [r['id'] for r in cases[:len(records)]]:
        raise ValueError('Confirmation inputs changed')
    engine = engine_for_student()
    engine.collective_rpc('math_student', args=params)
    for batch in batched(cases[len(records):], 48 if model == 'frozen' else 32):
        prompts = [prompt_for(row) if model == 'frozen' else row['prompt']+'\n\n'+DESCRIPTION for row in batch]
        initial = [stage(r) for r in generate(engine, [prompt_ids(engine, text) for text in prompts], BUDGET)]
        if model == 'frozen':
            records.extend(grade(row, out) for row,out in zip(batch,initial,strict=True))
        else:
            actions = [execute(r['text']) for r in initial]
            followups = []
            for i,(prompt,first,action) in enumerate(zip(prompts,initial,actions,strict=True)):
                remaining = BUDGET - first['tokens']
                if action['status'] != 'direct' and remaining > 0:
                    ids = followup_ids(engine, prompt, first['text'], action, actual=True)
                    followups.append((i, ids, remaining))
            responses = generate_followups(engine, followups)
            records.extend(grade(row, first, responses.get(i), action)
                           for i,(row,first,action) in enumerate(zip(batch,initial,actions,strict=True)))
        save(partial, results)
        print(arm, len(records), '/', len(cases), sum(r['correct'] for r in records), 'correct', flush=True)
    save(path, results)
    partial.unlink(missing_ok=True)


def summarize(directory):
    cases = read(directory/'cases.json')
    protocol = read(directory/'protocol.json')
    if protocol['cases_sha256'] != sha(directory/'cases.json') or len(cases) != protocol['n']:
        raise ValueError('Confirmation data fingerprint changed')
    scored = {}
    scores = {}
    for arm in ARMS:
        receipt = read(directory/f'{arm}.json')
        scored[arm] = rows = receipt['predictions']
        if (receipt['inputs']['arm'] != arm or receipt['inputs']['maximum_tokens'] != BUDGET
            or receipt['inputs']['cases_sha256'] != protocol['cases_sha256']):
            raise ValueError('Unexpected experiment arm or allowance')
        for case,row in zip(cases,rows,strict=True):
            action = execute(row['first']['text']) if arm == ARMS[1] else None
            if grade(case,row['first'],row['followup'],action) != row:
                raise ValueError(f'Grading replay differs for {arm}/{case["id"]}')
        scores[arm] = {'correct':sum(r['correct'] for r in rows),'n':len(rows),
                       'generated_tokens':sum(r['tokens'] for r in rows),
                       'caps':sum(r['hit_cap'] for r in rows),'max_actual_tokens':max(r['tokens'] for r in rows),
                       'correct_by_family':{family:sum(r['family']==family and r['correct'] for r in rows)
                                            for family in FAMILIES}}
        if arm == ARMS[1]:
            scores[arm]['calculator_calls'] = dict(Counter(r['action']['status'] for r in rows))
            scores[arm]['calculator_results_delivered'] = sum(r['action']['status']=='executed' and r['followup'] is not None for r in rows)
    difference = paired(scored[ARMS[1]], scored[ARMS[0]])
    passed = difference['difference_pp'] >= MINIMUM_PP and difference['ci95_pp'][0] > 0
    return {'scores':scores, 'candidate_minus_baseline':difference, 'gate_passed':passed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare','evaluate','report'))
    parser.add_argument('--directory', type=Path, default=DIRECTORY)
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--historical-case-file', type=Path, action='append', default=[])
    args = parser.parse_args()
    if args.mode == 'prepare':
        print(len(prepare(args.directory,args.historical_case_file)), 'registered cases', flush=True)
    elif args.mode == 'evaluate':
        if args.arm is None:
            parser.error('--arm is required for evaluate')
        args.directory.mkdir(parents=True,exist_ok=True)
        with (args.directory/f'{args.arm}.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            evaluate(args.directory,args.arm)
    else:
        result = summarize(args.directory)
        save(args.directory/'summary.json', result)
        print(result)


if __name__ == '__main__':
    main()
