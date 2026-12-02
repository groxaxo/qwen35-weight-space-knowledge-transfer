from pathlib import Path
import sys,json,time,gc,unicodedata,re
import numpy as np
SRC=Path('/example/work/qwen35-transfer-v3-20261203')
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(SRC))
from common import read_json,atomic_json,load_npz,digest
from runtime import Runtime
from generic_probe import measure
from scoring import score_answer
def norm(s):
    s=unicodedata.normalize('NFKC',str(s)).strip().casefold()
    s=re.sub(r'^(answer|result|output|respuesta)\s*:\s*','',s)
    return re.sub(r'\s+',' ',s.rstrip('.').strip().strip(chr(34)).strip(chr(39))).strip()
def evaluate(runtime,cases,name):
    import torch
    outputs=[];start=time.monotonic()
    for i,c in enumerate(cases):
        rendered=runtime.tokenizer.apply_chat_template([{'role':'user','content':c['prompt']}],
                            tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inputs=runtime.tokenizer(rendered,return_tensors='pt',add_special_tokens=False).to(runtime.device)
        with torch.inference_mode():
            gen=runtime.model.generate(**inputs,max_new_tokens=32,do_sample=False,
                        num_beams=1,use_cache=True,logits_to_keep=1,
                        pad_token_id=runtime.tokenizer.pad_token_id if runtime.tokenizer.pad_token_id is not None
                        else runtime.tokenizer.eos_token_id)
        response=runtime.tokenizer.decode(gen[0,inputs.input_ids.shape[1]:],skip_special_tokens=True).strip()
        score=(bool(score_answer(response,c['answers'])['correct']) if c['fact_id']
               else norm(response) in set(norm(a) for a in c['answers']))
        outputs.append({'id':c['id'],'group':c['group'],'correct':score,'output':response})
        if (i+1)%20==0:print(json.dumps({'arm':name,'progress':i+1,'total':len(cases)}),flush=True)
    return {'predictions':outputs,'seconds':round(time.monotonic()-start,1)}
def summarize(results,cases):
    labels={c['id']:c for c in cases}
    for name,entry in results.items():
        p=entry['predictions']
        groups={}
        for q in p:
            g='edited' if labels[q['id']]['fact_id'] else 'preservation'
            groups.setdefault(g,[]).append(q)
            groups.setdefault(q['group'],[]).append(q)
        entry['counts']={g:{'correct':sum(x['correct'] for x in ps),'total':len(ps)} for g,ps in groups.items()}
        entry['recall']=entry['counts']['edited']['correct']
        entry['preservation']=entry['counts']['preservation']['correct']
    base={x['id']:x for x in results['base']['predictions']}
    old={x['id']:x for x in results['v3']['predictions']}
    for name,entry in results.items():
        p={x['id']:x for x in entry['predictions']}
        preserv=[id for id,c in labels.items() if c['fact_id'] is None]
        entry['lost_base_controls']=[id for id in preserv if base[id]['correct'] and not p[id]['correct']]
        entry['lost_v3_controls']=[id for id in preserv if old[id]['correct'] and not p[id]['correct']]
        entry['generic_ratio_vs_base']=entry['perplexity']['perplexity']/results['base']['perplexity']['perplexity']
    return results
def main():
    cfg=read_json(SRC/'experiment.json')
    candidates=read_json(ROOT/'candidates.json')
    assert candidates['complete']
    validation=read_json(ROOT/'validation.json')
    cases=validation['cases']
    mems=[('v3',SRC/read_json(SRC/'runs/selection.json')['selected']['artifact'])]+[(c['id'],Path(c['artifact'])) for c in candidates['models']]
    corpus=SRC/'data/generic_validation.jsonl'
    inputs={'data':digest(ROOT/'validation.json'),'candidates':digest(ROOT/'candidates.json'),
            'corpus':digest(corpus),'model':cfg['student_revision']}
    if (ROOT/'validation_results.json').exists():
        results=read_json(ROOT/'validation_results.json')
        if results['contracts']!=inputs:raise RuntimeError('Existing validation has mismatched hashes')
    else:results={'complete':False,'contracts':inputs,'arms':{}}
    runtime=Runtime(cfg['student_path'],layers=(23,))
    original=runtime.snapshot_weights((23,))
    original_hashes=runtime.weight_hashes(23)
    try:
        for name,path in [('base',None),*mems]:
            if name in results['arms']:continue
            hashes=runtime.restore_weights(original)
            assert hashes['23']==original_hashes
            if path is not None:
                mem=load_npz(path);runtime.apply_memory(23,mem)
            out=evaluate(runtime,cases,name)
            out['perplexity']=measure(runtime,corpus,max_tokens=256)
            out['weights']=runtime.weight_hashes(23)
            out['source_patch_sha256']=digest(path) if path else None
            results['arms'][name]=out
            atomic_json(ROOT/'validation_results.json',results)
            print(json.dumps({'finished_arm':name,'edited_correct':sum(q['correct'] for q in out['predictions'] if q['group'] in ('en','es')),
                'ppl':round(out['perplexity']['perplexity'],3)}),flush=True)
        results['arms']=summarize(results['arms'],cases)
        results['complete']=True
        atomic_json(ROOT/'validation_results.json',results)
        orig=results['arms']['v3']
        qualified=[]
        for candidate in candidates['models']:
            entry=results['arms'][candidate['id']]
            pass_rules={
                'better_recall_than_published':entry['recall']>orig['recall'],
                'no_net_preservation_loss_vs_published':entry['preservation']>=orig['preservation'],
                'generic_perplexity_increase_at_most_5pct':entry['generic_ratio_vs_base']<=1.05,
                'at_most_two_published_correct_controls_lost':len(entry['lost_v3_controls'])<=2}
            entry['validation_gates']=pass_rules
            if all(pass_rules.values()):qualified.append((candidate['id'],entry))
        qualified.sort(key=lambda x:(-x[1]['recall'],-x[1]['preservation'],x[1]['generic_ratio_vs_base'],x[0]))
        diagnostic=sorted([(c['id'],results['arms'][c['id']]) for c in candidates['models']],key=lambda x:(-x[1]['recall'],-x[1]['preservation'],x[1]['generic_ratio_vs_base'],x[0]))[0][0]
        selected=qualified[0][0] if qualified else diagnostic
        chosen=results['arms'][selected]
        report={'complete':True,'candidate':selected,'promotable_validation':bool(qualified),
                'diagnostic_winner':diagnostic,'reason':'passed all gates' if qualified else 'no candidate passed all validation gates',
                'selected_patch_sha256':next(x['sha256'] for x in candidates['models'] if x['id']==selected),
                'validation_sha256':digest(ROOT/'validation_results.json'),'original_student_hashes':original_hashes,
                'v3_baseline_recall':orig['recall'],'selected_recall':chosen['recall'],
                'v3_preservation':orig['preservation'],'selected_preservation':chosen['preservation'],
                'v3_generic_ratio':orig['generic_ratio_vs_base'],'selected_generic_ratio':chosen['generic_ratio_vs_base'],
                'selection_frozen_before_new_test':True}
        atomic_json(ROOT/'frozen_selection.json',report)
        print(json.dumps({'selection':report}),flush=True)
    finally:
        runtime.restore_weights(original)
        assert runtime.weight_hashes(23)==original_hashes
        runtime.close()
if __name__=='__main__':main()
