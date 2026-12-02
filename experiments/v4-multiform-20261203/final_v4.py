from pathlib import Path
import sys,json,gc,time
SRC=Path('/example/work/qwen35-transfer-v3-20261203')
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(SRC))
from common import read_json,atomic_json,load_npz,digest
from runtime import Runtime
from generic_probe import measure
from validate_v4 import evaluate,summarize
def main():
    cfg=read_json(SRC/'experiment.json')
    selection=read_json(ROOT/'frozen_selection.json')
    assert selection['complete'] and selection['selection_frozen_before_new_test']
    assert digest(ROOT/'validation_results.json')==selection['validation_sha256']
    cases=read_json(ROOT/'sealed_test.json')['cases']
    val=read_json(ROOT/'validation.json')['cases']
    assert not set(x['prompt'] for x in cases)&set(x['prompt'] for x in val)
    orig_patch=SRC/read_json(SRC/'runs/selection.json')['selected']['artifact']
    chosen=next(c for c in read_json(ROOT/'candidates.json')['models'] if c['id']==selection['candidate'])
    edit_path=Path(chosen['artifact'])
    assert digest(edit_path)==selection['selected_patch_sha256']
    paths={'base':None,'v3':orig_patch,'v4':edit_path}
    inputs={'test':digest(ROOT/'sealed_test.json'),'selected':digest(ROOT/'frozen_selection.json'),'v3':digest(orig_patch),'v4':digest(edit_path)}
    data=read_json(ROOT/'final_results.json') if (ROOT/'final_results.json').exists() else {'complete':False,'contract':inputs,'arms':{}}
    assert data['contract']==inputs
    runtime=Runtime(cfg['student_path'],layers=(23,))
    snapshot=runtime.snapshot_weights((23,))
    original=runtime.weight_hashes(23)
    try:
        for name,path in paths.items():
            if name in data['arms']:continue
            runtime.restore_weights(snapshot)
            assert runtime.weight_hashes(23)==original
            if path:
                runtime.apply_memory(23,load_npz(path))
            row=evaluate(runtime,cases,name)
            row['perplexity']=measure(runtime,SRC/'data/sealed/generic_test.jsonl')
            row['weights_sha256']=runtime.weight_hashes(23)
            data['arms'][name]=row
            atomic_json(ROOT/'final_results.json',data)
            print(json.dumps({'finished':name,'edit_correct':sum(q['correct'] for q in row['predictions'] if q['group'] in ('en','es')),
                        'ppl':round(row['perplexity']['perplexity'],2)}),flush=True)
    finally:
        runtime.restore_weights(snapshot)
        assert runtime.weight_hashes(23)==original
        runtime.close()
    if 'teacher' not in data['arms']:
        teacher=Runtime(cfg['teacher_path'],layers=())
        try:
            row=evaluate(teacher,cases,'teacher')
            row['perplexity']=measure(teacher,SRC/'data/sealed/generic_test.jsonl')
            data['arms']['teacher']=row
            atomic_json(ROOT/'final_results.json',data)
        finally:teacher.close()
    data['arms']=summarize(data['arms'],cases)
    data['complete']=True
    atomic_json(ROOT/'final_results.json',data)
    # Output every individual deterioration as an audit requirement.
    groups={}
    for n,row in data['arms'].items():
        groups[n]={'counts':row['counts'],'ppl':row.get('perplexity',{}).get('perplexity')}
    cases_by={c['id']:c for c in cases}
    base={p['id']:p for p in data['arms']['base']['predictions']}
    prev={p['id']:p for p in data['arms']['v3']['predictions']}
    new={p['id']:p for p in data['arms']['v4']['predictions']}
    changed=[{'id':k,'group':cases_by[k]['group'],'fact_id':cases_by[k]['fact_id'],
              'answers':cases_by[k]['answers'],'original':base[k],'v3':prev[k],'v4':new[k]}
             for k in cases_by if base[k]['correct']!=new[k]['correct'] or prev[k]['correct']!=new[k]['correct']]
    report={'complete':True,'selection_sha256':inputs['selected'],'test_sha256':inputs['test'],'groups':groups,
            'changed_cases':changed,'validation_promotable':selection['promotable_validation'],
            'v4_patch':str(edit_path),'model_original_unchanged':True,
            'no_teacher_used_for_student_edits':True,'scope':'Previously selected 18 facts with newly worded multilingual/record prompts. Small preservation test, no claim of broad knowledge transfer.'}
    atomic_json(ROOT/'FINAL_REPORT.json',report)
    print(json.dumps({'final_metrics':groups,'changed_cases':len(changed),'validation_promotable':selection['promotable_validation']}),flush=True)
if __name__=='__main__':main()
