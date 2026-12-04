import unittest
from controller import *
class Fake:
 def __init__(self,x):self.x=x;self.calls=0
 def validate(self,files,tests):self.calls+=1;return self.x
C={'id':'u','family':'u','source':'unit','signature':'def f(x)','spec':'Return x.','public':[{'args':repr((i,)),'expected':str(i)} for i in range(3)]}
def rec(**kw):
 return {'task_id':'u','suite_sha256':hash_obj(C['public']),'candidate_sha256':'x','attempt':1,'resource':None,'code_valid':True,'infrastructure':False,'category':'test_failure','passed':False,'pass_count':1,'checks':[],**kw}
class TestController(unittest.TestCase):
 def test_types(self):
  t=typed_test('def f(x)',{'args':'(1,)','expected':'[(1, 2)]'})
  self.assertIn('_fr_actual=f(*(1,))',t);self.assertEqual(t.count('_fr_actual=f('),1)
  ast.parse(t)
 def test_literal_only(self):
  with self.assertRaises(ValueError):typed_test('def f(x)',{'args':'(f(),)','expected':'1'})
 def test_contract_boundary(self):
  with self.assertRaises(AssertionError):build_prompt(dict(C,withheld=['SECRET']))
 def test_mismatched_receipt(self):
  with self.assertRaises(AssertionError):build_prompt(C,receipt=rec(task_id='v'))
  with self.assertRaises(AssertionError):build_prompt(C,receipt=rec(suite_sha256='bad'))
 def test_feedback(self):
  r=rec(checks=[{'check_id':1,'passed':False,'input':'(1,)','expected':'1','actual_typed':['str','x',1]}])
  self.assertIn('Observed typed value',build_prompt(C,receipt=r))
  self.assertNotIn('Faulty proposed implementation',build_prompt(C,receipt=r))
 def test_no_feedback(self):
  self.assertNotIn('Actual public execution feedback',build_prompt(C))
 def test_best(self):
  self.assertEqual(choose([rec(attempt=1,pass_count=2),rec(attempt=2,pass_count=1)])['attempt'],1)
 def test_tie(self):
  self.assertEqual(choose([rec(attempt=2),rec(attempt=1)])['attempt'],1)
 def test_pass(self):
  self.assertEqual(choose([rec(attempt=1,pass_count=2),rec(attempt=2,passed=True,pass_count=3)])['attempt'],2)
 def test_infra(self):
  with self.assertRaises(ValueError):choose([rec(infrastructure=True)])
  x=receipt_from_result(C,'raw','def f(x):return x',1,Fake({'error':'unknown','passed':False,'exit_code':137}))
  self.assertTrue(x['infrastructure'])
 def test_oom(self):
  x=receipt_from_result(C,'raw','def f(x):return x',1,Fake({'error':'Execution memory limit exceeded','resource_failure':'memory','container_state':{'OOMKilled':True}}))
  self.assertFalse(x['infrastructure']);self.assertEqual(x['resource'],'memory')
 def test_partial(self):
  x=receipt_from_result(C,'raw','def f(x):return x',1,Fake({'passed':True,'results':[{'passed':True}]}))
  self.assertTrue(x['infrastructure'])
 def test_receipt(self):
  b=Fake({'passed':False,'results':[{'passed':True},{'passed':False,'error':'NameError: name \'json\' is not defined'},{'passed':False,'error':'AssertionError: FR_VALUE ["int","4"]'}]})
  x=receipt_from_result(C,'raw','def f(x):return x',1,b)
  self.assertEqual(b.calls,1);self.assertEqual(x['pass_count'],1);self.assertEqual(x['checks'][1]['exception'],'NameError: missing name json');self.assertEqual(x['checks'][2]['actual_typed'],['int','4'])
  self.assertEqual(x['candidate_sha256'],hash_text('def f(x):return x'))
 def test_signature(self):
  check_signature('def f(x):return x','def f(x)')
  with self.assertRaises(ValueError):check_signature('def f(y):return y','def f(x)')
  with self.assertRaises(ValueError):check_signature('def f(x):return x\ndef f(x):return x','def f(x)')
 def test_seed(self):
  self.assertEqual(seed_for('a',1),seed_for('a',1));self.assertNotEqual(seed_for('a',1),seed_for('a',2))
 def test_error_redaction(self):
  self.assertEqual(normalize_error('SyntaxError: secret source text'),'SyntaxError: invalid or incomplete Python')
  self.assertEqual(normalize_error('RuntimeError: arbitrary traceback'),'RuntimeError')
if __name__=='__main__':unittest.main()
