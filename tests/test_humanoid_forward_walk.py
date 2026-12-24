"""Footstep motion must not substitute for low-slip net torso advance."""
import unittest,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_forward_walk_task import forward_step_quality,body_progress_rates
from humanoid_g1_frames import resolve_g1_settings

class ForwardWalkTests(unittest.TestCase):
 def quality(self,advance=.02,slip=0.,air=.1):
  return forward_step_quality(torch.tensor([advance]),torch.tensor([slip]),torch.tensor([air]))
 def test_in_place_step_has_no_forward_quality(self):
  q,valid=self.quality(advance=0);self.assertEqual(q.item(),0);self.assertFalse(valid.item())
 def test_small_real_advance_gets_gradual_credit(self):
  values=[self.quality(advance=x)[0].item() for x in (.005,.01,.02)]
  self.assertLess(values[0],values[1]);self.assertLess(values[1],values[2]);self.assertTrue(self.quality(advance=.01)[1].item())
 def test_support_slip_or_unsupported_hop_cannot_count_as_forward_step(self):
  clean=self.quality()[0]
  for kw in ({'slip':.03},{'air':.02}):
   q,valid=self.quality(**kw);self.assertFalse(valid.item());self.assertLess(q.item(),clean.item())
 def test_backward_cycle_cannot_farm_positive_quality(self):
  forward=self.quality(advance=.02)[0];backward=self.quality(advance=-.02)[0]
  self.assertLess(backward.item(),0);self.assertLessEqual((forward+backward).item(),0)
 def rates(self,body=.05,support_forward=0.,slip=0.,load=90.,safe=True):
  return body_progress_rates(torch.tensor([body]),torch.tensor([support_forward]),torch.tensor([slip]),torch.tensor([load]),torch.tensor([[body,0.,0.]]),torch.tensor([safe]),90.)
 def test_stationary_body_gets_no_forward_credit(self):
  r=self.rates(body=0);self.assertAlmostEqual(r['forward_progress'].item(),0,places=6);self.assertAlmostEqual(r['track_lin_vel_xy'].item(),0,places=6)
 def test_support_sliding_forward_with_body_gets_no_useful_progress(self):
  self.assertEqual(self.rates(body=.05,support_forward=.05)['forward_progress'].item(),0)
  self.assertLess(self.rates(slip=.1)['forward_progress'].item(),self.rates()['forward_progress'].item())
 def test_forward_motion_requires_real_support_and_upright_body(self):
  for kw in ({'load':0.},{'load':10.},{'safe':False}):self.assertEqual(self.rates(**kw)['forward_progress'].item(),0)
  self.assertLess(self.rates(body=-.05)['forward_progress'].item(),0)
 def test_profiles_remain_separate(self):
  self.assertEqual(resolve_g1_settings('advance','+X')[2],'g1_walk_v15_advance_plusx')
  self.assertEqual(resolve_g1_settings('grounded','+X')[2],'g1_walk_v14_grounded_plusx')

if __name__=='__main__':unittest.main()
