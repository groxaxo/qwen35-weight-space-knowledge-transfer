"""Run the V21 exact-calculator candidate route for a single problem."""
import argparse
import json

from exact_tools import DESCRIPTION, execute
from pilot import BUDGET, followup_ids, generate_followups, stage
from runtime import engine_for_student, generate, options, prompt_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('problem')
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()

    params, _ = options('v21')
    engine = engine_for_student()
    engine.collective_rpc('math_student', args=params)
    prompt = args.problem + '\n\n' + DESCRIPTION
    ids = prompt_ids(engine, prompt)
    if len(ids) + BUDGET > 4096:
        parser.error('The problem plus the 2,048-token generation allowance exceeds the model context')
    first = stage(generate(engine, [ids], BUDGET)[0])
    action = execute(first['text'])
    remaining = BUDGET - first['tokens']
    final = None
    if action['status'] != 'direct' and remaining:
        ids = followup_ids(engine, prompt, first['text'], action, actual=True)
        final = generate_followups(engine, [(0, ids, remaining)])[0]
    text = (final or first)['text']
    tokens = first['tokens'] + (final['tokens'] if final else 0)
    if not 0 <= tokens <= BUDGET:
        raise RuntimeError('Generation exceeded the registered allowance')
    if args.json:
        print(json.dumps({'output':text, 'max_generated_tokens': BUDGET, 'generated_tokens':tokens,
                          'first':first, 'calculator':action, 'followup':final}, ensure_ascii=False))
    else:
        print(text)


if __name__ == '__main__':
    main()
