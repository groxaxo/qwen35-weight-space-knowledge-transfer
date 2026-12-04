"""Public-only candidate selection and typed feedback. Model code is not run on host."""
from __future__ import annotations
import ast,hashlib,json,re
def hash_text(s):return hashlib.sha256(s.encode()).hexdigest()
def hash_obj(x):return hash_text(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')))
def function_name(sig):
 m=re.match(r'def\s+([A-Za-z_]\w*)\s*\(',sig)
 if not m:raise ValueError('Invalid function signature')
 return m.group(1)
# The trusted test computes its actual value exactly once, then asserts nested type
# and value equality. A bounded serialization is emitted through the old receipt.
# Do not use eval on the host; literal_eval is for trusted test data only.
TYPE_HELPER = '''
import builtins as _fr_b
import json as _fr_j
def _fr_shape(v,depth=0):
    t=_fr_b.type(v)
    if depth>=6:return ['depth-limit']
    if t in (int,float,bool,str,type(None)):
        if t is str:return ['str',v[:120],len(v)]
        if t in (int,float):return [t.__name__,_fr_b.repr(v)[:80]]
        return [t.__name__,v]
    if t in (tuple,list):
        return [t.__name__,len(v),[_fr_shape(x,depth+1) for x in v[:8]]]
    if t is dict:
        return ['dict',len(v),[[_fr_shape(k,depth+1),_fr_shape(w,depth+1)] for k,w in list(v.items())[:8]]]
    return ['unsupported',t.__name__[:60]]
def _fr_equal(a,b):
    if _fr_b.type(a) is not _fr_b.type(b):return False
    if _fr_b.type(a) in (list,tuple):
        return len(a)==len(b) and all(_fr_equal(x,y) for x,y in zip(a,b))
    if _fr_b.type(a) is dict:
        return len(a)==len(b) and all(any(_fr_equal(k,j) and _fr_equal(v,w) for j,w in b.items()) for k,v in a.items())
    return _fr_b.type(a) in (int,float,bool,str,type(None)) and a==b
'''
def typed_test(sig,c):
 name=function_name(sig)
 args=ast.literal_eval(c['args']);expected=ast.literal_eval(c['expected'])
 if not isinstance(args,tuple):raise ValueError('expected positional argument tuple')
 # AST literal_eval is limited to trusted task contracts, not model outputs.
 return TYPE_HELPER+f"\n_fr_expected={expected!r}\n_fr_actual={name}(*{args!r})\nif not _fr_equal(_fr_actual,_fr_expected):\n    raise AssertionError('FR_VALUE '+_fr_j.dumps(_fr_shape(_fr_actual),ensure_ascii=True,separators=(',',':'))[:380])\n"
def public_text(c):
 return "\n".join(f"{i+1}. {function_name(c['signature'])}(*{x['args']}) -> {x['expected']}" for i,x in enumerate(c['public']))
def validate_contract(c):
 assert set(c)=={'id','family','source','signature','spec','public'}
 assert len(c['public'])>=3
 assert len({hash_obj(x) for x in c['public']})==len(c['public'])
 for x in c['public']:typed_test(c['signature'],x)
def build_prompt(c,prior=None,receipt=None,history=()):
 validate_contract(c)
 pre='Write a fresh complete Python implementation using the specification and public examples.'
 if prior is not None:pre='Review the supplied faulty program and return a complete corrected Python implementation.'
 p=pre+'\nReturn only one complete Python code block. Preserve the required interface. Use only ordinary pure Python and permitted standard-library modules; no files, network, subprocesses, printing, test code, or explanations.\n\nSpecification:\n'+c['spec']+'\n\nRequired interface:\n'+c['signature']+'\n\nPublic input -> expected output (exact types):\n'+public_text(c)
 if prior is not None:p+='\n\nFaulty proposed implementation:\n'+prior
 if receipt is not None:
  assert receipt['task_id']==c['id'] and receipt['suite_sha256']==hash_obj(c['public'])
  p+='\n\nActual public execution feedback for the previous candidate:\n'+render(c,receipt,history)
 return p
def normalize_error(e):
 # Never return arbitrary candidate source lines or whole tracebacks.
 # Only known exception class and bounded, narrowly validated metadata.
 e=str(e or '')
 cls=e.split(':',1)[0]
 if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,50}',cls):return 'execution failure'
 if cls=='NameError':
  m=re.search(r"name '([A-Za-z_][A-Za-z0-9_]{0,60})' is not defined",e)
  if m:return f"NameError: missing name {m.group(1)}"
 if cls=='SyntaxError':return 'SyntaxError: invalid or incomplete Python'
 if cls=='ValueError':return 'ValueError: invalid value or code policy'
 return cls
def observed_error(e):
 e=str(e or '')
 if e.startswith('AssertionError: FR_VALUE '):
  try:
   v=json.loads(e[len('AssertionError: FR_VALUE '):])
   return {'category':'wrong_result','actual_typed':v}
  except ValueError:return {'category':'wrong_result','actual_typed':None,'detail':'actual serialization truncated'}
 return {'category':'exception','exception':normalize_error(e)}
def check_signature(code,sig):
 # Enforce call interface rather than annotation spelling. Required name,
 # positional/keyword parameter names and kinds must be retained.
 a=ast.parse(sig.rstrip(':')+':\n    pass').body[0]
 b=[n for n in ast.parse(code).body if isinstance(n,ast.FunctionDef) and n.name==a.name]
 if len(b)!=1:raise ValueError('missing or duplicate required function')
 def shape(args):
  return ([x.arg for x in args.posonlyargs],[x.arg for x in args.args], [x.arg for x in args.kwonlyargs],
   args.vararg.arg if args.vararg else None,args.kwarg.arg if args.kwarg else None,len(args.defaults),[x is None for x in args.kw_defaults])
 if shape(a.args)!=shape(b[0].args):raise ValueError('signature mismatch')
def receipt_from_result(c,raw,code,attempt,box):
 expected_n=len(c['public']);casehash=hash_obj(c['public'])
 r={'task_id':c['id'],'attempt':attempt,'candidate_sha256':hash_text(code if code is not None else raw),'raw_sha256':hash_text(raw),'suite_sha256':casehash,'code_valid':code is not None,'passed':False,'pass_count':0,'expected_count':expected_n,'resource':None,'infrastructure':False,'checks':[]}
 if code is None:
  r['category']='parse_or_policy';return r
 res=box.validate({'solution.py':code},[typed_test(c['signature'],q) for q in c['public']])
 r['sandbox']=res
 if res.get('resource_failure')=='memory' and (res.get('container_state') or {}).get('OOMKilled') is True:
  r['resource']='memory';r['category']='resource';return r
 if res.get('resource_failure')=='timeout' and res.get('error')=='Execution timeout':
  r['resource']='timeout';r['category']='resource';return r
 outcomes=res.get('results')
 if res.get('error') or not isinstance(outcomes,list) or len(outcomes)!=expected_n or not all(type(q.get('passed')) is bool for q in outcomes):
  r['infrastructure']=True;r['category']='infrastructure';return r
 for i,q in enumerate(outcomes):
  r['checks'].append({'check_id':i+1,'passed':q['passed'],'input':c['public'][i]['args'],'expected':c['public'][i]['expected'],**({} if q['passed'] else observed_error(q.get('error')))})
 r['pass_count']=sum(x['passed'] for x in r['checks']);r['passed']=r['pass_count']==expected_n;r['category']='pass' if r['passed'] else 'test_failure'
 assert r['passed']==res['passed']
 return r
def render(c,r,history=()):
 assert r['task_id']==c['id'] and r['suite_sha256']==hash_obj(c['public'])
 assert not r['infrastructure']
 if r['category']=='parse_or_policy':parts=['Invalid or incomplete Python, or interface/code-policy rejection.']
 elif r['resource']:parts=['Execution exceeded '+r['resource']+' limit. Ensure the algorithm terminates and respects resource bounds.']
 else:
  parts=[]
  for x in r['checks']:
   if x['passed']:continue
   a=f"Check {x['check_id']} failed: input {x['input']}; expected {x['expected']}."
   if x.get('actual_typed') is not None:a+=' Observed typed value '+json.dumps(x['actual_typed'],ensure_ascii=False,separators=(',',':'))+'.'
   elif x.get('exception'):a+=' '+x['exception']+'.'
   else:a+=' Observed result differs (details omitted).'
   parts.append(a)
  parts.append('Passed checks: '+','.join(str(x['check_id']) for x in r['checks'] if x['passed']))
 cats=list(dict.fromkeys(h['category'] for h in history if h['category']!='pass'))[-3:]
 if cats:parts.append('Earlier failure categories: '+', '.join(cats))
 return '\n'.join(parts)
def selection_key(r):
 return (int(r['passed']),r['pass_count'],int(r['resource'] is None),int(r['code_valid']),-r['attempt'])
def choose(records):
 if not records or any(r['infrastructure'] for r in records):raise ValueError('Unresolved or empty candidate history')
 return max(records,key=selection_key)
def seed_for(id,attempt):
 return int(hash_text(f'{id}|{20261204+attempt-1}')[:8],16)
def split_contracts(rows):
 pubs=[];hidden={};refs={}
 for r in rows:
  c={k:r[k] for k in ('id','family','source','signature','spec','public')}
  validate_contract(c)
  assert not {hash_obj(q) for q in c['public']}&{hash_obj(q) for q in r['withheld']}
  pubs.append(c);hidden[c['id']]=r['withheld'];refs[c['id']]={'reference':r['reference'],'faulty':r['faulty']}
 return pubs,hidden,refs
