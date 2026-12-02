#!/usr/bin/env python3
"""Fresh-process complete-checkpoint replay; never applies an editing hook."""
from __future__ import annotations
import time
from common import ROOT, announce, atomic_json, digest, read_json
from evaluate import build_cases, prepare_test
from runtime import Runtime
from scoring import score_answer

def main():
    frozen=prepare_test()
    original=read_json(ROOT/'runs'/'test_results.json')
    export=read_json(ROOT/'runs'/'export.json')
    if not original.get('complete') or not export.get('complete'):
        raise RuntimeError('Final test and verified export must both be complete')
    selection_sha=digest(ROOT/'runs'/'selection.json')
    if original['selection_sha256']!=selection_sha or export['selection_sha256']!=selection_sha:
        raise RuntimeError('Replay artifacts refer to different selections')
    path=__import__('pathlib').Path(export['path'])
    for name,info in export['files'].items():
        if digest(path/name)!=info['sha256']:raise RuntimeError('Export bytes differ from verified inventory')
    cases=build_cases('test',frozen['selected_edit_ids'])
    if [c['case_id'] for c in cases]!=original['case_order']:
        raise RuntimeError('Replay test cases changed')
    expected={r['case_id']:r for r in original['arms']['selected']['predictions']}
    rt=Runtime(path,layers=())
    started=time.monotonic();rows=[]
    try:
        hashes={str(L):rt.weight_hashes(L) for L in frozen['modified_layers']}
        if hashes!=frozen['arms']['selected']['actual_weight_sha256']:
            raise RuntimeError('Loaded exported matrices differ from frozen selected weights')
        for i,case in enumerate(cases):
            generated=rt.generate(case['record'],case['variant'],supported=False,capture=False,
                                  intervention=None,max_new_tokens=32)
            detail=score_answer(generated['prediction'],case['answers'],case['competitors'])
            old=expected[case['case_id']]
            row={'case_id':case['case_id'],'prediction':generated['prediction'],
                 'correct':detail['correct'],'expected_prediction':old['prediction'],
                 'identical':generated['prediction']==old['prediction'] and detail==old['score_detail']}
            rows.append(row)
            if (i+1)%20==0 or i+1==len(cases):
                announce(stage='fresh_checkpoint_replay',completed=i+1,total=len(cases),
                         all_identical=all(r['identical'] for r in rows))
        same=all(r['identical'] for r in rows)
        result={'complete':True,'case_count':len(rows),'all_predictions_identical':same,
                'matches':sum(r['identical'] for r in rows),'rows':rows,
                'selection_sha256':selection_sha,'test_results_sha256':digest(ROOT/'runs'/'test_results.json'),
                'export_sha256':digest(ROOT/'runs'/'export.json'),
                'loaded_actual_weight_sha256':hashes,'runtime':rt.metadata,
                'seconds':time.monotonic()-started,'teacher_loaded':False,
                'runtime_edit_hooks':False,'reference_context_used':False,
                'note':'Serialization reproducibility check on the same frozen test; not a second independent evaluation.'}
        atomic_json(ROOT/'runs'/'export_replay.json',result)
        promote=bool(same and original['behavioral_gate_passed'])
        atomic_json(ROOT/'runs'/'promotion.json',{
            'complete':True,'promote_for_this_registered_factual_scope':promote,
            'behavioral_gate_passed':original['behavioral_gate_passed'],
            'fresh_checkpoint_replay_exact':same,'selection_sha256':selection_sha,
            'test_results_sha256':digest(ROOT/'runs'/'test_results.json'),
            'export_replay_sha256':digest(ROOT/'runs'/'export_replay.json'),
            'scope':original['scope'],'production_service_deployed':False})
        announce(stage='replay_complete',identical=same,matches=result['matches'],
                 total=len(rows),promote_for_registered_scope=promote)
        if not same:raise RuntimeError('Fresh complete checkpoint did not reproduce all frozen outputs')
    finally:rt.close()

if __name__=='__main__':main()
