"""Run the matched V26 first-attempt pilot with a 2,048-token budget."""
import argparse
from collections import Counter
from collections.abc import Mapping
import fcntl
from fractions import Fraction
from hashlib import sha256
import itertools
import json
from pathlib import Path
import random

from runtime import engine_for_student, generate, options, paired, prompt_ids
from common import COMPACT, FAMILIES, MODEL_REV, final_answer, read, save, sha, wrapper_answer
from exact_tools import DESCRIPTION, equivalent, execute
import generators
from verified_curriculum import solve, verify


HERE = Path(__file__).resolve().parent
RUN = HERE / "run"
CASES = RUN / "cases.json"
BUDGET = 2048
SEED = 26012026
MODELS = ("frozen", "v21")
CONDITIONS = ("direct", "exact", "withheld")


def build_cases(seed=SEED):
    rng = random.Random(seed)
    rows = []
    for family in FAMILIES:
        create = getattr(generators, family)
        for _ in range(50):
            prompt, spec = create(rng)
            gold = solve(family, spec)
            if not verify(family, spec, gold):
                raise ValueError(f"Unverified {family} case")
            ident = sha256(json.dumps([family, spec], sort_keys=True).encode()).hexdigest()
            rows.append({"id":ident,"family":family,"prompt":prompt,"instance":spec,"solution":gold})
    rng.shuffle(rows)
    ids = {r["id"] for r in rows}
    if len(ids) != 200:
        raise ValueError("Pilot must have exactly 200 independent problem instances")
    return rows


def prepare():
    rows = build_cases()
    save(CASES, rows, immutable=True)
    return rows


def stage(output):
    out = output.outputs[0]
    return {"text":out.text,"tokens":len(out.token_ids),"hit_cap":out.finish_reason == "length"}


def grade(case, first, followup=None, action=None):
    last = first if followup is None else followup
    answer = wrapper_answer(last["text"])
    if answer is None:
        extracted = final_answer(last["text"],last["hit_cap"])
        if extracted is not None:
            answer = wrapper_answer(f"Final answer: {extracted}")
    gold = Fraction(case["solution"]["answer"])
    total = first["tokens"] + (followup["tokens"] if followup else 0)
    if total > BUDGET:
        raise ValueError("Generation exceeded the registered budget")
    return {"id":case["id"],"family":case["family"],"correct":answer==gold,
            "answer":str(answer) if answer is not None else None,"tokens":total,
            "hit_cap":last["hit_cap"],"first":first,"followup":followup,"action":action,
            "setup_correct":equivalent(case,action) if action else None,
            "executed_answer_correct":Fraction(action["answer"])==gold
            if action and action["status"]=="executed" else None}


def followup_ids(engine, prompt, draft, action, actual):
    if action["status"] == "invalid":
        result = "The calculation request was invalid. Use your own reasoning."
    elif actual:
        result = "The calculator returned " + json.dumps({"answer":action["answer"],"steps":action["steps"]}) + "."
    else:
        result = "The calculator is unavailable for this attempt. Use your own reasoning."
    messages = [{"role":"user","content":prompt},{"role":"assistant","content":draft},
                {"role":"user","content":result+" Finish with `Final answer: ` followed by one exact number."}]
    encoded = engine.get_tokenizer().apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                                                          enable_thinking=False)
    return encoded["input_ids"] if isinstance(encoded, Mapping) else encoded


def generate_followups(engine, prompts):
    from vllm import SamplingParams

    outputs = {}
    pack, size = [], 0
    for item in [*prompts, None]:
        if pack and (item is None or size+len(item[1]) > 8192):
            arguments = [{"prompt_token_ids":ids} for _,ids,_ in pack]
            settings = [SamplingParams(temperature=0,max_tokens=remaining) for _,_,remaining in pack]
            for (index,_,_), output in zip(pack,engine.generate(arguments,settings,use_tqdm=False),strict=True):
                outputs[index] = stage(output)
            pack, size = [], 0
        if item is not None:
            if len(item[1])+item[2] > 4096:
                raise ValueError("Follow-up plus output allowance exceeds the pinned model context")
            pack.append(item)
            size += len(item[1])
    return outputs


def assess_batch(engine, batch, direct):
    instruction = COMPACT if direct else DESCRIPTION
    prompts = [f"{row['prompt']}\n\n{instruction}" for row in batch]
    first = [stage(out) for out in generate(engine,[prompt_ids(engine,p) for p in prompts],BUDGET)]
    if direct:
        return {"direct":[grade(row,out) for row,out in zip(batch,first,strict=True)]}
    actions = [execute(out["text"]) for out in first]
    result = {}
    for condition in ("exact","withheld"):
        pending = []
        for i,(prompt,out,action) in enumerate(zip(prompts,first,actions,strict=True)):
            remaining = BUDGET-out["tokens"]
            if action["status"] != "direct" and remaining > 0:
                ids = followup_ids(engine,prompt,out["text"],action,condition=="exact")
                pending.append((i,ids,remaining))
        turns = generate_followups(engine,pending)
        result[condition] = [grade(row,out,turns.get(i),action)
                             for i,(row,out,action) in enumerate(zip(batch,first,actions,strict=True))]
    return result


def run_model(engine, rows, model, direct):
    mode = "direct" if direct else "calculation"
    conditions = ("direct",) if direct else ("exact","withheld")
    path = RUN / f"{model}.{mode}.json"
    progress = path.with_suffix(".progress")
    params, hashes = options(model)
    signature = {"model":model,"base_revision":MODEL_REV,"mode":mode,"max_generated_tokens":BUDGET,
                 "cases_sha256":sha(CASES),"runner_sha256":sha(Path(__file__)),
                 "tools_sha256":sha(HERE/"exact_tools.py"),**hashes}
    prior = path if path.is_file() else progress
    data = read(prior) if prior.is_file() else {"inputs":signature,"scores":{key:[] for key in conditions}}
    scores = data["scores"]
    done = len(scores[conditions[0]])
    if data["inputs"] != signature or any([x["id"] for x in scores[key]] != [r["id"] for r in rows[:done]]
                                           for key in conditions):
        raise ValueError("Saved evaluation does not match the registered inputs and case ordering")
    if path.is_file():
        if done != len(rows):
            raise ValueError("Final receipt is incomplete")
        return
    engine.collective_rpc("math_student",args=params)
    for batch in itertools.batched(rows[done:],48 if direct else 32):
        results = assess_batch(engine,batch,direct)
        for key in conditions:
            scores[key].extend(results[key])
        save(progress,data)
        print(model,mode,len(scores[conditions[0]]),
              {key:sum(r["correct"] for r in scores[key]) for key in conditions},flush=True)
    save(path,data)
    progress.unlink(missing_ok=True)


def report(directory=RUN, *, write=True):
    all_rows = {}
    for model in MODELS:
        for mode in ("direct","calculation"):
            path = directory / f"{model}.{mode}.json"
            if path.is_file():
                for key,rows in read(path)["scores"].items():
                    all_rows[f"{model}_{key}"] = rows
    for model in MODELS:
        if f"{model}_exact" in all_rows:
            a,b = (all_rows[f"{model}_{key}"] for key in ("exact","withheld"))
            if any(x["first"]!=y["first"] or x["action"]!=y["action"] for x,y in zip(a,b,strict=True)):
                raise ValueError("Tool-output comparison must share first generations and calls")
    scores = {}
    for label,rows in all_rows.items():
        scores[label] = {"n":len(rows),"correct":sum(r["correct"] for r in rows),
                         "tokens":sum(r["tokens"] for r in rows),"hit_cap":sum(r["hit_cap"] for r in rows),
                         "parsed":sum(r["answer"] is not None for r in rows),
                         "by_family":{family:sum(r["family"]==family and r["correct"] for r in rows) for family in FAMILIES}}
        if label.endswith("_exact"):
            scores[label].update({"actions":dict(Counter(r["action"]["status"] for r in rows)),
                                  "correct_setups":sum(r["setup_correct"] for r in rows),
                                  "correct_executed_answers":sum(r["executed_answer_correct"] is True for r in rows),
                                  "correctly_executed_but_final_wrong":sum(r["executed_answer_correct"] is True and not r["correct"] for r in rows)})
    comparisons = {}
    for model in MODELS:
        for left,right in (("exact","withheld"),("exact","direct"),("withheld","direct")):
            a,b = (f"{model}_{key}" for key in (left,right))
            if a in all_rows and b in all_rows:
                comparisons[f"{a}_minus_{b}"] = paired(all_rows[a],all_rows[b])
    for condition in CONDITIONS:
        a,b = (f"{model}_{condition}" for model in MODELS)
        if a in all_rows and b in all_rows:
            comparisons[f"{a}_minus_{b}"] = paired(all_rows[a],all_rows[b])
    summary = {"complete":len(scores)==6,"max_generated_tokens_per_problem":BUDGET,
               "scores":scores,"paired":comparisons}
    if write:
        save(directory/"summary.json", summary)
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("prepare","evaluate","report"))
    args = cli.parse_args()
    if args.mode == "report":
        report()
        return
    rows = prepare()
    if args.mode == "prepare":
        print(len(rows),sha(CASES),flush=True)
        return
    with (RUN/"evaluate.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        engine = engine_for_student()
        for model in MODELS:
            for direct in (True,False):
                run_model(engine,rows,model,direct)
                report()


if __name__ == "__main__":
    main()
