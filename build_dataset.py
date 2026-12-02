#!/usr/bin/env python3
"""Build deterministic, fresh CounterFact true-fact pools without model access.

Source labels remain annotations until each selected edit is independently
checked. No CounterFact target_new label is used as a training fact. Held-out
wordings test retention of edited facts, not acquisition of unseen facts.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import unicodedata

SEED = "qwen35-transfer-v2-20261203-01"
SOURCE_URL = "https://rome.baulab.info/data/dsets/counterfact.json"
SOURCE_SHA = "d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f"
KNOWN_SHA = "61daca55318bb5260c1e62e133debef9102c7b278bbc7b19dd2ac655543f333a"
PRIOR_192_SHA = "586780c0ad81fa24f406fbe7af313c6ff44abcc04d31e87cf92b9e62b05fcd23"

# First four use immutable historical events or the named entity's capital.
# P36 includes historical entities/subdivisions: selected facts need source audit.
RELATIONS = {
    "P19": ("birthplace", "{subject} was born in {answer}.", [
        "Where was {subject} born?", "The birthplace of {subject} is",
        "Name the place in which {subject} was born.", "{subject} was born in",
        "What place is recorded as {subject}'s birthplace?", "In what location did {subject}'s birth take place?",
        "I am checking a biography: where did {subject} come into the world?",
        "Which place should be entered as the birth location for {subject}?", "Give the birthplace associated with {subject}."]),
    "P20": ("deathplace", "{subject} died in {answer}.", [
        "Where did {subject} die?", "The place of death of {subject} is",
        "Name the place in which {subject} died.", "{subject} died in",
        "What place is recorded as {subject}'s death location?", "In what location did {subject}'s death occur?",
        "I am checking a biography: where did {subject} pass away?",
        "Which place should be entered as the death location for {subject}?", "Give the place of death associated with {subject}."]),
    "P36": ("capital", "The capital of {subject} is {answer}.", [
        "What is the capital of {subject}?", "The capital city of {subject} is",
        "Name the capital of {subject}.", "{subject} has its capital at",
        "Which city serves as the capital of {subject}?", "What place is the seat of government of {subject}?",
        "I am checking a geography entry: what is the capital of {subject}?",
        "Which city should be listed as the capital for {subject}?", "Give the capital associated with {subject}."]),
    "P740": ("formation_place", "{subject} was founded in {answer}.", [
        "Where was {subject} founded?", "The place where {subject} was formed is",
        "Name the location in which {subject} was founded.", "{subject} was formed in",
        "What was the founding location of {subject}?", "In what place was {subject} first established?",
        "I am checking an organization's history: where was {subject} originally formed?",
        "Which place should be entered as the formation location for {subject}?", "Give the founding place associated with {subject}."]),
    "P17": ("country", "{subject} is located in {answer}.", [
        "In which country is {subject} located?", "The country containing {subject} is"]),
    "P30": ("continent", "{subject} is located in {answer}.", [
        "On which continent is {subject} located?", "The continent containing {subject} is"]),
    "P27": ("citizenship", "{subject} has citizenship of {answer}.", [
        "Of which country is {subject} a citizen?", "{subject} has citizenship of"]),
    "P495": ("country_of_origin", "The country of origin of {subject} is {answer}.", [
        "What is the country of origin of {subject}?", "{subject} originates from"]),
    "P37": ("official_language", "An official language of {subject} is {answer}.", [
        "Name an official language of {subject}.", "An official language in {subject} is"]),
    "P101": ("field_of_work", "{subject} works in the field of {answer}.", [
        "What is the field of work of {subject}?", "{subject}'s field of work is"]),
    "P1303": ("instrument", "{subject} plays the instrument {answer}.", [
        "Which musical instrument does {subject} play?", "An instrument played by {subject} is"]),
}
EDIT_RELATIONS = {"P19", "P20", "P36", "P740"}
INSTRUCTION = "Answer the factual question with only the requested name or phrase.\n"
VARIANT_NAMES = ["train_a", "train_b", "train_c", "train_d", "validation_a", "validation_b", "test_a", "test_b", "test_c"]

# Explicit equivalents are fixed before any model generation. No answer labels
# are learned from validation/test predictions. City vs country are not aliases.
ALIASES = {
    "New York City": ["New York", "NYC"], "New York": ["New York City", "NYC"],
    "Washington, D.C.": ["Washington DC", "Washington, DC", "Washington D.C."],
    "Washington, D. C.": ["Washington DC", "Washington, DC", "Washington, D.C."],
    "St. Petersburg": ["Saint Petersburg", "St Petersburg"],
    "Saint Petersburg": ["St. Petersburg", "St Petersburg"],
    "United States of America": ["United States", "USA", "U.S.A.", "U.S."],
    "United States": ["United States of America", "USA", "U.S.A.", "U.S."],
    "United Kingdom": ["UK", "U.K."], "Czech Republic": ["Czechia"],
    "Republic of Ireland": ["Ireland"], "South Korea": ["Republic of Korea"],
    "North Korea": ["Democratic People's Republic of Korea"],
    "People's Republic of China": ["China"],
    "Ho Chi Minh City": ["Saigon"], "Beijing": ["Peking"],
}


def norm(value):
    return " ".join(unicodedata.normalize("NFKC", str(value)).casefold().split())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rank(*parts):
    return hashlib.sha256((SEED + "|" + "|".join(map(str, parts))).encode()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def read_rows(path):
    text = path.read_text()
    return json.loads(text) if text.lstrip().startswith("[") else [json.loads(s) for s in text.splitlines() if s.strip()]


def aliases(answer):
    return list(dict.fromkeys([answer] + ALIASES.get(answer, [])))


def variant(base, index):
    template = RELATIONS[base["relation"]][2][index]
    prompt = INSTRUCTION + template.format(subject=base["subject"])
    start = len(INSTRUCTION) + template.index("{subject}")
    span = [start, start + len(base["subject"])]
    prefix = "Reference fact: " + base["support_statement"] + "\n\n"
    return {"id": VARIANT_NAMES[index], "completion": {
        "prompt": prompt, "subject_span": span, "answers": base["answers"],
        "competitors": base["competitors"],
        "support_prompt": prefix + prompt,
        "support_query_subject_span": [len(prefix) + x for x in span],
    }}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, default=Path(__file__).parent / "source")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--prior-exposure", type=Path, action="append", default=[])
    parser.add_argument("--calibration", type=int, default=1024)
    parser.add_argument("--edit", type=int, default=192)
    parser.add_argument("--anchors", type=int, default=64)
    parser.add_argument("--locality-test", type=int, default=64)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Refusing to overwrite an existing dataset")
    source_path = args.source_dir / "counterfact.json"
    known_path = args.source_dir / "known_1000.json"
    assert sha(source_path) == SOURCE_SHA, "Source snapshot hash mismatch"
    assert sha(known_path) == KNOWN_SHA, "Known-fact snapshot hash mismatch"
    source = json.loads(source_path.read_text())
    known = {(norm(r["subject"]), r["relation_id"], norm(r["attribute"])) for r in json.loads(known_path.read_text())}
    prior_paths = [args.source_dir / "prior_192.jsonl"] + args.prior_exposure
    old_subjects, old_ids, previous = set(), set(), []
    for path in prior_paths:
        rows = read_rows(path)
        for r in rows:
            subject = r.get("source_subject", r.get("subject"))
            assert subject
            old_subjects.add(norm(subject))
            case = r.get("counterfact_case_id", r.get("case_id"))
            if case is None:
                case = int(r["id"].split("_")[-1])
            old_ids.add(int(case))
        previous.append({"path": str(path), "sha256": sha(path), "records": len(rows)})
    assert sha(prior_paths[0]) == PRIOR_192_SHA
    candidates, rejected = [], Counter()
    by_subject = defaultdict(list)
    for r in source:
        rr = r["requested_rewrite"]
        rel, sub, ans = rr["relation_id"], rr["subject"].strip(), rr["target_true"]["str"].strip()
        if rel not in RELATIONS:
            continue
        if r["case_id"] in old_ids or norm(sub) in old_subjects:
            rejected["previous_exposure"] += 1
            continue
        if not sub or not ans or len(sub) > 100 or len(ans) > 60 or any(c in sub + ans for c in "\r\n\t"):
            rejected["invalid_text"] += 1
            continue
        # Prevent answer leakage in the subject, including frozen aliases.
        if any(re.search(r"(?<!\w)" + re.escape(norm(a)) + r"(?!\w)", norm(sub)) for a in aliases(ans)):
            rejected["answer_in_subject"] += 1
            continue
        row = dict(id=f"cf2_{r['case_id']:05d}", subject=sub, relation=rel,
                   relation_name=RELATIONS[rel][0], answers=aliases(ans),
                   support_statement=RELATIONS[rel][1].format(subject=sub, answer=ans),
                   # The source's requested false answer is a fixed contradiction
                   # check, never a teaching label. It avoids broad location
                   # vocabularies falsely treating city+country as two answers.
                   competitors=[rr["target_new"]["str"]],
                   annotation_status="CounterFact_target_true_requires_selected_fact_verification",
                   source={"url": SOURCE_URL, "case_id": r["case_id"], "pararel_idx": r["pararel_idx"],
                           "target_true": rr["target_true"], "original_prompt": rr["prompt"],
                           "target_entity_url": "https://www.wikidata.org/wiki/" + rr["target_true"]["id"]},
                   known_priority=(norm(sub), rel, norm(ans)) in known)
        candidates.append(row)
        by_subject[norm(sub)].append(row)
    pool_spec = {"edit": args.edit, "locality_anchor": args.anchors, "locality_test": args.locality_test, "calibration": args.calibration}
    chosen, used = [], set()
    # Allocate all small pools before calibration so scarce capital labels are
    # not consumed by a larger calibration quota. No model outputs enter order.
    for pool, quota in pool_spec.items():
        allowed = EDIT_RELATIONS if pool == "edit" else set(RELATIONS)
        counts, answer_counts = Counter(), Counter()
        for _ in range(quota):
            eligible = [r for r in candidates if r["relation"] in allowed and norm(r["subject"]) not in used]
            if not eligible:
                raise RuntimeError(f"Insufficient fresh subjects for {pool}")
            row = min(eligible, key=lambda r: (
                counts[r["relation"]], not r["known_priority"] if pool == "calibration" else 0,
                answer_counts[(r["relation"], norm(r["answers"][0]))], rank(pool, r["id"])))
            used.add(norm(row["subject"]))
            counts[row["relation"]] += 1
            answer_counts[(row["relation"], norm(row["answers"][0]))] += 1
            chosen.append(dict(row, pool=pool))
    files = {"calibration.jsonl": [], "edit_train.jsonl": [], "edit_validation.jsonl": [],
             "sealed/edit_test.jsonl": [], "locality_anchors.jsonl": [], "sealed/locality_test.jsonl": [],
             "same_subject_controls.jsonl": [], "source_provenance.jsonl": []}
    for row in chosen:
        pool = row["pool"]
        if pool == "edit":
            destinations = [("edit_train.jsonl", range(4)), ("edit_validation.jsonl", [4, 5]), ("sealed/edit_test.jsonl", [6, 7, 8])]
        elif pool == "calibration":
            destinations = [("calibration.jsonl", [0])]
        elif pool == "locality_anchor":
            destinations = [("locality_anchors.jsonl", [0])]
        else:
            destinations = [("sealed/locality_test.jsonl", [0, 1])]
        for filename, indices in destinations:
            files[filename].append(dict(row, variants=[variant(row, i) for i in indices]))
        files["source_provenance.jsonl"].append({k: v for k, v in row.items() if k != "variants"})
        if pool == "edit":
            alternatives = [r for r in by_subject[norm(row["subject"])] if r["relation"] != row["relation"] and not set(map(norm, r["answers"])) & set(map(norm, row["answers"]))]
            if alternatives:
                c = min(alternatives, key=lambda r: rank("control", r["id"]))
                c = dict(c, id=row["id"] + "_control", edit_fact_id=row["id"], pool="same_subject_control", control_kind="other_source_relation", variants=[variant(c, 0)])
            else:
                subject = row["subject"]
                question = f'What is the first letter in the name "{subject}"? Reply with one letter only.'
                start = question.index(subject)
                comp = {"prompt": question, "subject_span": [start, start + len(subject)], "answers": [subject[0]], "competitors": []}
                c = dict(id=row["id"] + "_control", edit_fact_id=row["id"], subject=subject,
                         relation="SPELLING", relation_name="first_letter", answers=[subject[0]],
                         pool="same_subject_control", control_kind="spelling_only_not_factual_locality",
                         variants=[{"id": "control", "completion": comp}])
            files["same_subject_controls.jsonl"].append(c)
    for name, rows in files.items():
        rows.sort(key=lambda r: rank(name.split("/")[-1], r["id"]))
        for r in rows:
            for v in r.get("variants", []):
                c = v["completion"]
                assert c["prompt"][slice(*c["subject_span"])] == r["subject"]
                if "support_prompt" in c:
                    assert c["support_prompt"][slice(*c["support_query_subject_span"])] == r["subject"]
        write_jsonl(args.output_dir / name, rows)
    assert len(chosen) == len(used) == sum(pool_spec.values())
    assert not used & old_subjects
    assert not {r["source"]["case_id"] for r in chosen} & old_ids
    manifest = {
        "version": 2, "seed": SEED, "source": {"url": SOURCE_URL, "sha256": SOURCE_SHA, "rows": len(source)},
        "known_priority_sha256": KNOWN_SHA, "previous_exposure_files": previous,
        "old_512_exclusion_verified": any(x["records"] == 512 for x in previous),
        "old_192_exclusion_verified": True, "unique_subjects": len(used),
        "pool_counts": pool_spec, "relations": {r: v[0] for r, v in RELATIONS.items()},
        "relation_counts": {p: dict(Counter(r["relation"] for r in chosen if r["pool"] == p)) for p in pool_spec},
        "same_subject_control_kinds": dict(Counter(r["control_kind"] for r in files["same_subject_controls.jsonl"])),
        "selection_rule": "Take first 24 by stable id among candidates with teacher correct and student incorrect on both train_a and train_b; factual verification and functional causal intervention gates precede any edit. No sealed-prompt selection.",
        "label_policy": "Source target_true plus frozen explicit equivalent aliases; selected edit facts require independent verification. Other correct answers can exist and must be audited before eligibility.",
        "support_policy": "Only after bare teacher agreement; student supported states are an oracle training construction, not held-out performance.",
        "heldout_scope": "Three unseen wordings per edited fact, not three independent facts; locality test subjects disjoint from calibration, edits and anchors.",
        "limitations": ["Prior 512 exclusion only verified when its file is provided.", "Some same-subject controls test spelling rather than a separate factual relation.", "A label match does not certify all source facts or rule out every contradiction."],
        "rejected": dict(rejected), "files": {name: {"records": len(rows), "variants": sum(len(r.get("variants", [])) for r in rows), "sha256": sha(args.output_dir / name), "sealed": name.startswith("sealed/")} for name, rows in files.items()},
    }
    write_json(args.output_dir / "MANIFEST.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
