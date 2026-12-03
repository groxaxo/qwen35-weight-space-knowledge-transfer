from pathlib import Path
import sys,json,collections,time
import numpy as np
SRC=Path('/example/work/work/qwen35-transfer-v3-20261203')
F=Path('/example/work/work/qwen35-transfer-followup-20261203')
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(SRC))
from common import read_json,jsonl,atomic_json,atomic_npz,digest
from runtime import Runtime
def main():
    config=read_json(SRC/'experiment.json')
    suite=read_json(F/'suite.json')
    cohort=set(read_json(SRC/'runs/training_selection.json')['edit_ids'])
    originals={r['id']:r for r in jsonl(SRC/'data/edit_train.jsonl') if r['id'] in cohort}
    rows=[c for c in suite['cases'] if c['fact_id'] in cohort]
    assert len(rows)==54
    before_hash=digest(SRC/'runs/base_mlp_L23.npz')
    model=Runtime(config['student_path'],layers=(23,))
    original=model.weight_hashes(23)
    X=[];D=[];groups=[];meta=[]
    started=time.monotonic()
    try:
        for i,c in enumerate(rows):
            record=originals[c['fact_id']]
            subj=record['subject'];st=c['prompt'].rfind(subj)
            assert st>=0
            prefix='Reference fact: '+record['support_statement']+'\n\n'
            completion={'prompt':c['prompt'],'subject_span':[st,st+len(subj)],'answers':c['answers'],'competitors':[],
                        'support_prompt':prefix+c['prompt'],'support_query_subject_span':[len(prefix)+st,len(prefix)+st+len(subj)]}
            v={'id':c['id'].split('/')[-1],'completion':completion}
            bare=model.capture_only(record,v)
            support=model.generate(record,v,supported=True,capture=True,max_new_tokens=32)
            support_style='regular'
            if not support['correct']:
                prefix='Reference fact: '+record['support_statement']+'\nOnly output the correct place name; no explanation, biography, or punctuation.\n\n'
                completion['support_prompt']=prefix+c['prompt']
                completion['support_query_subject_span']=[len(prefix)+st,len(prefix)+st+len(subj)]
                support=model.generate(record,v,supported=True,capture=True,max_new_tokens=32)
                support_style='explicit'
            delta=np.asarray(support['states']['h23']-bare['states']['h23'],np.float32)
            # Direct causal intervention must be able to recover the answer
            # before its value can be committed as an eligible training row.
            inject=model.generate(record,v,intervention={'layer':23,'position':'final','mode':'add','value':delta},max_new_tokens=32)
            included=bool(support['correct'] and inject['correct'])
            # Keep every diagnostic record, but only causally supported
            # rows enter the fit. Out-of-format examples that fail remain
            # negative evidence, never reported as successful transfer.
            m={'id':c['id'],'fact_id':c['fact_id'],'group':c['group'],'support_correct':support['correct'],
               'oracle_correct':inject['correct'],'included':included,'support_style':support_style,
               'support_output':support['prediction'],'oracle_output':inject['prediction'],
               'delta_l2':round(float(np.linalg.norm(delta)),4)}
            meta.append(m)
            if included:
                X.append(bare['states']['x23'].astype(np.float32))
                D.append(delta)
                groups.append(c['fact_id'])
            if (i+1)%9==0 or i+1==len(rows):
                atomic_json(ROOT/'capture_progress.json',{'processed':i+1,'total':len(rows),'details':meta,'included':len(groups),'source_weight_hashes':original,
                    'source_model':config['student_path'],'target':'final-prompt student block23 contextual residual'})
                print(json.dumps({'capture':i+1,'total':len(rows),'selected_rows':len(groups),'supported':sum(m['support_correct'] for m in meta),
                      'oracle':sum(m['oracle_correct'] for m in meta)}),flush=True)
        if not X:raise RuntimeError('No causally eligible augmented rows')
        atomic_npz(ROOT/'v4_capture.npz',X=np.stack(X).astype(np.float32),D=np.stack(D).astype(np.float32),groups=np.array(groups))
        atomic_json(ROOT/'capture_report.json',{'complete':True,'rows':len(groups),'by_group':dict(collections.Counter(m['group'] for m in meta if m['included'])),
                    'details':meta,'model_weights_unchanged':original==model.weight_hashes(23),'source_hash_unchanged':digest(SRC/'runs/base_mlp_L23.npz')==before_hash,
                    'capture_hash':digest(ROOT/'v4_capture.npz'),'source_suite_sha256':digest(F/'suite.json'),'source_selection_sha256':digest(SRC/'runs/selection.json'),'elapsed_s':round(time.monotonic()-started,1)})
        assert original==model.weight_hashes(23)
    finally:model.close()
if __name__=='__main__':main()
