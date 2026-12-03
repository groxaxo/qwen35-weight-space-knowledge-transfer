from pilot_common import *
from student_stage import snapshot,weight_hashes,apply
def main():
 seed()
 final=read_json(RUN/'FINAL_REPORT.json')
 assert final['complete'] and final['original_hashes_verified']
 rows=split('sealed_test')[:P['batch_size']]
 m,t=load('student08b');apply_v5(m);base=snapshot(m);before=weight_hashes(base)
 report={}
 for name in ('v5','projected_refined','direct128'):
  patch=None if name=='v5' else RUN/(name+'.npz')
  apply(m,base,patch)
  raw=generate(m,t,[r['prompt'] for r in rows])
  expect=read_json(RUN/(name+'_test_code.json'))['predictions'][:len(rows)]
  assert [e['id'] for e in expect]==[r['id'] for r in rows]
  report[name]={'exact':sum(x==e['raw'] for x,e in zip(raw,expect)),'total':len(rows),'patch_hash':digest(patch) if patch else P['baseline_v5_sha256']}
 assert apply(m,base)==before
 put('fresh_replay.json',{'results':report,'restored':True,'all_exact':all(x['exact']==x['total'] for x in report.values()),'note':'fresh process reconstruction from compact BF16 patch; rejected model not exported or deployed'})
 say(stage='fresh_replay',results=report)
if __name__=='__main__':main()
