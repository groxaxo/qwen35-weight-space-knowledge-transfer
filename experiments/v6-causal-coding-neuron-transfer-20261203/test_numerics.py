import unittest
import numpy as np
import torch
from student_stage import fit_map,fit_values,caprows,paired
class TestNumerics(unittest.TestCase):
 def test_biasless_map(self):
  torch.manual_seed(1)
  x=torch.randn(400,8);w=torch.randn(8,12);y=x@w
  fit=torch.arange(len(x))%5!=0
  a,rec=fit_map(x,y,fit)
  self.assertEqual(a.shape,(8,12))
  self.assertLess(rec['holdout_relative_rmse'],.1)
  self.assertGreater(rec['holdout_mean_cosine'],.98)
 def test_value_fit_and_cap(self):
  torch.manual_seed(2)
  a=torch.randn(200,6);w=torch.randn(4,6)*.1;y=a@w.T
  prior=torch.zeros_like(w);lim=torch.ones(6)
  v,rec=fit_values(a,y,torch.ones(len(a)),prior,lim)
  self.assertLess(rec['relative_fit_error'],.15)
  self.assertTrue((v.norm(dim=0)<=lim+1e-6).all())
  v,_=fit_values(a,y*100,torch.ones(len(a)),prior,lim)
  self.assertTrue((v.norm(dim=0)<=lim+1e-6).all())
 def test_tiny_activation_floor(self):
  torch.manual_seed(3)
  a=torch.randn(100,5)*1e-7;y=torch.randn(100,3)
  w,rec=fit_values(a,y,torch.ones(100),torch.zeros(3,5),torch.ones(5)*.3)
  self.assertTrue(torch.isfinite(w).all())
  self.assertTrue((w.norm(dim=0)<=.30001).all())
  self.assertGreaterEqual(rec['feature_floor'],1e-4)
 def test_paired(self):
  a={'predictions':[{'id':str(i),'passed':v} for i,v in enumerate([True,False,False,True])]}
  b={'predictions':[{'id':str(i),'passed':v} for i,v in enumerate([True,True,True,False])]}
  c=paired(a,b);self.assertEqual(c['recoveries'],2);self.assertEqual(c['regressions'],1);self.assertEqual(c['delta_pp'],25.)
if __name__=='__main__':unittest.main()
