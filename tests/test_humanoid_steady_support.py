import math
import sys
from pathlib import Path
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_steady_support_task import steady_motion_terms,supported_two_step_event,SETTINGS

class SteadySupportTests(unittest.TestCase):
 def terms(self,vx=.05,vy=0.,vz=0.,offset=0.,height=.315,bearing=True):
  scalar=lambda x:torch.tensor([x],dtype=torch.float32)
  return steady_motion_terms(torch.tensor([[vx,vy,vz]]),scalar(vx),scalar(0),scalar(0),scalar(100),scalar(offset),scalar(height),torch.tensor([bearing]),torch.tensor([True]),100.)
 def test_progress_caps_at_command(self):
  a,_,_=self.terms();b,p,_=self.terms(vx=.2)
  torch.testing.assert_close(a['forward_progress'],b['forward_progress'])
  self.assertGreater(float(p['forward_overspeed']),0)
  self.assertGreater(float(sum(a.values())),float(sum(b.values())-sum(p.values())))
 def test_stationary_does_not_earn_progress(self):
  r,_,_=self.terms(vx=0.)
  self.assertEqual(float(r['forward_progress']),0.)
  self.assertAlmostEqual(float(r['track_lin_vel_xy']),0.,places=6)
 def test_weight_shift_allowance(self):
  _,p,c=self.terms(vy=.1,offset=.08)
  self.assertEqual(float(p['lateral_speed']+p['lateral_corridor']),0.)
  self.assertEqual(float(c),1.)
 def test_lateral_escape_costs(self):
  _,p,c=self.terms(vy=.3,offset=.3)
  self.assertGreater(float(p['lateral_speed']),0.)
  self.assertGreater(float(p['lateral_corridor']),0.)
  self.assertLess(float(c),.01)
 def test_loaded_descent_costs(self):
  _,p,_=self.terms(height=.25,vz=-.3)
  self.assertGreater(float(p['support_height']),0.)
  self.assertGreater(float(p['support_descent']),0.)
  _,p,_=self.terms(height=.25,vz=-.3,bearing=False)
  self.assertEqual(float(sum(p.values())),0.)
 def test_two_steps_need_retained_upright_support(self):
  steps=torch.tensor([2,1,2,2,2,2,2]);forward=torch.tensor([2,1,1,2,2,2,2])
  retained=torch.tensor([True,True,True,False,True,True,True])
  height=torch.tensor([.3,.3,.3,.3,.27,.3,.3])
  gz=torch.tensor([-1.,-1.,-1.,-1.,-1.,-math.cos(math.radians(30)),-1.])
  already=torch.tensor([False,False,False,False,False,False,True])
  self.assertEqual(supported_two_step_event(steps,forward,retained,height,gz,already).tolist(),[True,False,False,False,False,False,False])
 def test_no_guard_or_success_reset(self):
  self.assertFalse(SETTINGS['stance_knee_guard_enabled'])
  self.assertFalse(SETTINGS['episode_success_terminates'])

if __name__=='__main__':unittest.main()
