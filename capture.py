#!/usr/bin/env python3
"""Capture teacher facts, select genuine training gaps, then student ICL targets.

This program never reads edit_validation.jsonl or anything in data/sealed.
All model calls are checkpointed under a full runtime/prompt/model contract.
"""
from __future__ import annotations
import argparse
import time
from common import (ROOT, CaptureCache, announce, atomic_json, digest, jsonl,
                    read_json, source_contract, variants)
from runtime import Runtime

def run_teacher(config):
    runtime = Runtime(config['teacher_path'], layers=config['teacher_layers'])
    cache = CaptureCache('teacher', config)
    started = time.monotonic(); count=0; totals={}
    try:
        for pool, names in [('calibration', None),('edit_train', config['eligibility_variants'])]:
            records = jsonl(ROOT/'data'/f'{pool}.jsonl')
            correct=0; calls=0
            for i,record in enumerate(records):
                vs = variants(record)[:1] if names is None else [v for v in variants(record) if v['id'] in names]
                for variant in vs:
                    result = cache.get(record,variant,runtime=runtime)
                    calls+=1; count+=1; correct+=int(result['correct'])
                if (i+1)%25==0 or i+1==len(records):
                    announce(stage='teacher',pool=pool,records=i+1,total=len(records),correct=correct,calls=calls)
            totals[pool]={'records':len(records),'calls':calls,'correct':correct}
        receipt={'complete':True,'role':'teacher','runtime':runtime.metadata,
                 'source_contract':source_contract(),'totals':totals,'calls':count,
                 'seconds':time.monotonic()-started}
        atomic_json(ROOT/'runs'/'teacher_capture.json',receipt)
        announce(stage='teacher_complete',**totals)
    finally:
        runtime.close()

def run_student(config):
    teacher_receipt=read_json(ROOT/'runs'/'teacher_capture.json')
    if not teacher_receipt.get('complete') or teacher_receipt['source_contract']!=source_contract():
        raise RuntimeError('Teacher capture not complete/current')
    teacher=CaptureCache('teacher',config); student=CaptureCache('student',config)
    runtime=Runtime(config['student_path'],layers=config['student_layers'])
    started=time.monotonic(); calls=0
    selection={'complete':False,'calibration_ids':[],'edit_ids':[],
               'candidate_audit':[],'eligible_bare_count':0,'source_contract':source_contract()}
    try:
        records=jsonl(ROOT/'data'/'calibration.jsonl')
        student_correct=0
        for i,record in enumerate(records):
            variant=variants(record)[0]
            t=teacher.get(record,variant)
            s=student.get(record,variant,runtime=runtime); calls+=1
            student_correct+=int(s['correct'])
            if t['correct'] and s['correct']:
                selection['calibration_ids'].append(record['id'])
            if (i+1)%50==0 or i+1==len(records):
                announce(stage='student_calibration',records=i+1,total=len(records),
                         joint_correct=len(selection['calibration_ids']),student_correct=student_correct)
        if len(selection['calibration_ids']) < config['minimum_calibration_facts']:
            atomic_json(ROOT/'runs'/'selection_incomplete.json',selection)
            raise RuntimeError(f"Too few joint-correct calibration facts: {len(selection['calibration_ids'])}")
        records=sorted(jsonl(ROOT/'data'/'edit_train.jsonl'), key=lambda r:r['id'])
        for i,record in enumerate(records):
            audit={'id':record['id'],'subject':record['subject'],'answers':record['answers'],
                   'bare':[],'selected':False}
            vs=[v for v in variants(record) if v['id'] in config['eligibility_variants']]
            if len(vs)!=2: raise ValueError('Exactly two eligibility phrasings are required')
            eligibility=True
            for v in vs:
                t=teacher.get(record,v)
                s=student.get(record,v,runtime=runtime); calls+=1
                audit['bare'].append({'variant':v['id'],'teacher':t['prediction'],
                                     'teacher_correct':t['correct'],'student':s['prediction'],
                                     'student_correct':s['correct']})
                eligibility &= bool(t['correct']) and not bool(s['correct'])
            if eligibility:
                selection['eligible_bare_count']+=1
                if len(selection['edit_ids'])<config['maximum_edit_facts']:
                    support=[]
                    for v in variants(record):
                        bare=student.get(record,v,runtime=runtime); calls+=1
                        s=student.get(record,v,supported=True,runtime=runtime); calls+=1
                        support.append({'variant':v['id'],'prediction':s['prediction'],'correct':s['correct']})
                    audit['supported']=support
                    if all(x['correct'] for x in support):
                        selection['edit_ids'].append(record['id']); audit['selected']=True
            selection['candidate_audit'].append(audit)
            if (i+1)%10==0 or i+1==len(records):
                atomic_json(ROOT/'runs'/'selection_incomplete.json',selection)
                announce(stage='student_selection',records=i+1,total=len(records),
                         eligible_bare=selection['eligible_bare_count'],selected=len(selection['edit_ids']))
        if len(selection['edit_ids'])<config['minimum_edit_facts']:
            raise RuntimeError(f"Too few verified knowledge gaps: {len(selection['edit_ids'])}")
        for pool in ['locality_anchors','same_subject_controls']:
            records=jsonl(ROOT/'data'/f'{pool}.jsonl')
            if pool=='same_subject_controls':
                records=[r for r in records if r.get('edit_fact_id',r['id']) in selection['edit_ids']]
            for i,record in enumerate(records):
                for v in variants(record):
                    student.get(record,v,runtime=runtime); calls+=1
                if (i+1)%25==0 or i+1==len(records):
                    announce(stage='student_anchors',pool=pool,records=i+1,total=len(records))
        selection['complete']=True
        selection['selected_order_rule']='First candidates in stable ID order with teacher correct and student semantically wrong on both eligibility phrasings, and student supported correct on all four training phrasings.'
        selection['runtime']=runtime.metadata
        selection['seconds']=time.monotonic()-started
        selection['cache_requests']=calls
        atomic_json(ROOT/'runs'/'training_selection.json',selection)
        atomic_json(ROOT/'runs'/'student_capture.json',{'complete':True,'source_contract':source_contract(),
                    'selection_sha256':digest(ROOT/'runs'/'training_selection.json'),
                    'joint_calibration_facts':len(selection['calibration_ids']),
                    'edit_facts':len(selection['edit_ids']),'seconds':selection['seconds']})
        announce(stage='student_complete',calibration_facts=len(selection['calibration_ids']),
                 edit_facts=len(selection['edit_ids']),eligible_bare_count=selection['eligible_bare_count'])
    finally:
        runtime.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('role',choices=['teacher','student']);args=p.parse_args()
    config=read_json(ROOT/'experiment.json')
    (ROOT/'runs').mkdir(exist_ok=True)
    (run_teacher if args.role=='teacher' else run_student)(config)

if __name__=='__main__': main()
