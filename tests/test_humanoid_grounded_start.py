"""Preparation support must be bounded and absent after release."""
import unittest,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_grounded_start import preparation_wrench,release_support

class GroundedStartTests(unittest.TestCase):
 def test_disabled_or_released_support_is_zero(self):
  x=torch.ones(2,3)
  for enabled,fraction in [(torch.zeros(2,dtype=torch.bool),1.),(torch.ones(2,dtype=torch.bool),0.)]:
   f,t=preparation_wrench(x,x,x,x,90.,enabled,fraction)
   self.assertEqual(f.abs().sum().item(),0);self.assertEqual(t.abs().sum().item(),0)
 def test_support_has_finite_bounds_and_tapers(self):
  x=torch.full((2,3),100.);z=torch.zeros_like(x);enabled=torch.tensor([True,False])
  full,torque=preparation_wrench(x,x,z,z,90.,enabled)
  half,_=preparation_wrench(x,x,z,z,90.,enabled,.5)
  self.assertLessEqual(full.abs().max().item(),100);self.assertLessEqual(torque.abs().max().item(),10)
  torch.testing.assert_close(half,full*.5);self.assertEqual(full[1].abs().sum().item(),0)
 def test_release_clears_and_checks_composer(self):
  from types import SimpleNamespace
  class Composer:
   def __init__(self):self.active=True;self.composed_force_as_torch=torch.ones(1,1,3);self.composed_torque_as_torch=torch.ones(1,1,3)
   def reset(self):self.active=False;self.composed_force_as_torch.zero_();self.composed_torque_as_torch.zero_()
  composer=Composer();release_support(SimpleNamespace(permanent_wrench_composer=composer));self.assertFalse(composer.active)
  composer.reset=lambda:None;composer.active=True
  with self.assertRaises(RuntimeError):release_support(SimpleNamespace(permanent_wrench_composer=composer))

if __name__=='__main__':unittest.main()
