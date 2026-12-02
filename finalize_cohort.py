#!/usr/bin/env python3
"""Apply independent factual/alias audit before fitting or unsealing evaluation.

Raw captures and the original labels remain immutable. Incorrect source labels,
valid alternative baseline answers and unresolved facts are removed, with a
receipt preserving the original candidate selection.
"""
from __future__ import annotations
from common import ROOT, atomic_json, digest, jsonl, read_json, announce
from scoring import score_answer

def main():
    for name in ('plato_maps.json','oracle_results.json','validation_results.json','test_started.json'):
        if (ROOT/'runs'/name).exists():raise RuntimeError('Cohort audit must precede fitting/evaluation')
    audit=read_json(ROOT/'runs'/'fact_audit.json')
    if not audit.get('complete'):raise RuntimeError('Source and baseline audit must be complete')
    aliases_doc=read_json(ROOT/'data'/'evaluation_aliases.json')
    aliases=aliases_doc.get('aliases',aliases_doc)
    selected_path=ROOT/'runs'/'training_selection.json'
    original_path=ROOT/'runs'/'training_selection_before_audit.json'
    student_path=ROOT/'runs'/'student_capture.json'
    selection=read_json(selected_path);student=read_json(student_path)
    if student['selection_sha256']!=digest(selected_path):raise RuntimeError('Capture selection hash changed')
    if original_path.exists():
        if selection.get('cohort_audit_sha256')==digest(ROOT/'runs'/'fact_audit.json'):
            announce(stage='cohort_already_audited',facts=len(selection['edit_ids']));return
        raise RuntimeError('An earlier cohort audit already exists; inspect it explicitly')
    original_ids=selection['edit_ids']
    keep=set(audit['keep_ids']);exclude=set(audit['exclude_ids'])
    if keep&exclude or keep|exclude!=set(original_ids):
        raise RuntimeError('Fact audit must partition the entire original selected cohort')
    config=read_json(ROOT/'experiment.json')
    if len(keep)<config['minimum_edit_facts']:raise RuntimeError('Too few verified factual gaps after audit')
    records={r['id']:r for r in jsonl(ROOT/'data'/'edit_train.jsonl')}
    rows={r['id']:r for r in selection['candidate_audit']}
    for ident in keep:
        gold=list(dict.fromkeys(records[ident]['answers']+list(aliases.get(ident,[]))))
        for row in rows[ident]['bare']:
            if not score_answer(row['teacher'],gold,records[ident].get('competitors'))['correct']:
                raise RuntimeError(f'Teacher lacks a correct verified answer: {ident}')
            if score_answer(row['student'],gold,records[ident].get('competitors'))['correct']:
                raise RuntimeError(f'Already-correct student cannot be a knowledge-gap candidate: {ident}')
    atomic_json(original_path,selection)
    selection.update(initial_edit_ids=original_ids,edit_ids=[i for i in original_ids if i in keep],
                     excluded_edit_ids=[i for i in original_ids if i in exclude],
                     cohort_audit_sha256=digest(ROOT/'runs'/'fact_audit.json'),
                     evaluation_aliases_sha256=digest(ROOT/'data'/'evaluation_aliases.json'),
                     cohort_audit_precedes_oracles_and_evaluation=True)
    atomic_json(selected_path,selection)
    student.update(selection_sha256=digest(selected_path),edit_facts=len(keep),
                   initial_edit_facts=len(original_ids),excluded_after_source_audit=len(exclude),
                   fact_audit_sha256=digest(ROOT/'runs'/'fact_audit.json'))
    atomic_json(student_path,student)
    announce(stage='cohort_finalized',original=len(original_ids),retained=len(keep),
             excluded=selection['excluded_edit_ids'])

if __name__=='__main__':main()
