"""Guard against grounded dragging, hopping and unlimited hovering rewards."""
from pathlib import Path
import sys,unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_landing_lift_task import lift_shaping_terms,WEIGHTS,EVENT_WEIGHTS
from humanoid_g1_frames import resolve_g1_settings


def case():
 return dict(contact=torch.tensor([[False,True]]),sole_height=torch.tensor([[.01,0.]]),
  sole_velocity=torch.zeros(1,2,3),normal_forces=torch.tensor([[0.,90.]]),goal=torch.tensor([0]),
  safe=torch.tensor([True]),relative_advance=torch.tensor([[.03,0.]]),air_time=torch.tensor([.1]),
  credited_air=torch.zeros(1),velocity=torch.tensor([[.2,0.,0.]]),forward_speed=torch.tensor([.2]),total_weight=90.)

class LiftTaskTests(unittest.TestCase):
 def test_grounded_forward_drag_never_earns_progress_or_lift(self):
  s=case();s['contact'][:]=True;s['sole_height'][:]=0;s['normal_forces'][:]=torch.tensor([[45.,45.]])
  s['sole_velocity'][0,0,0]=.1
  r,p,_,air=lift_shaping_terms(**s)
  self.assertTrue(all(v.item()==0 for v in r.values()))
  self.assertGreater(p['feet_slide'].item()+p['goal_drag'].item(),0)
  self.assertFalse(air.any())
 def test_contacting_toe_height_does_not_count_as_airborne(self):
  s=case();s['contact'][:]=True
  r,_,_,air=lift_shaping_terms(**s)
  self.assertEqual(r['goal_lift'].item(),0);self.assertFalse(air.any())
 def test_real_supported_lift_and_swing_earn_credit(self):
  r,_,_,air=lift_shaping_terms(**case())
  self.assertTrue(all(v.item()>0 for v in r.values()));self.assertTrue(air.item())
 def test_no_support_weak_support_or_fall_cannot_earn_air_credit(self):
  for mode in ('flight','weak','fall'):
   s=case()
   if mode=='flight':s['contact'][:]=False
   elif mode=='weak':s['normal_forces'][0,1]=10
   else:s['safe'][:]=False
   r,_,u,air=lift_shaping_terms(**s)
   self.assertTrue(all(v.item()==0 for v in r.values()));self.assertFalse(air.item());self.assertEqual(u.item(),0)
 def test_swing_budget_prevents_hovering_reward_stream(self):
  s=case();s['credited_air'][:]=.25
  r,_,_,_=lift_shaping_terms(**s)
  self.assertTrue(all(v.item()==0 for v in r.values()))
  s['air_time'][:]=.6
  _,p,_,_=lift_shaping_terms(**s);self.assertGreater(p['long_goal_air'].item(),0)
 def test_low_load_drag_penalty_does_not_disappear(self):
  s=case();s['contact'][:]=True;s['sole_velocity'][0,0,0]=.1
  s['normal_forces'][:]=torch.tensor([[1.,89.]])
  _,low,_,_=lift_shaping_terms(**s)
  s['normal_forces'][:]=torch.tensor([[45.,45.]])
  _,high,_,_=lift_shaping_terms(**s)
  torch.testing.assert_close(low['feet_slide'],high['feet_slide'])
  self.assertAlmostEqual(low['feet_slide'].item(),.3,places=6)
 def test_left_right_reflection_preserves_rates(self):
  s=case();left=lift_shaping_terms(**s)
  for key in ('contact','sole_height','sole_velocity','normal_forces','relative_advance'):s[key]=s[key].flip((1,))
  s['goal'][:]=1;right=lift_shaping_terms(**s)
  for a,b in zip(left[:2],right[:2]):
   for key in a:torch.testing.assert_close(a[key],b[key])
 def test_configuration_is_separate_and_progress_is_reduced(self):
  self.assertEqual(resolve_g1_settings('lift','+X')[2],'g1_walk_v11_lift_plusx')
  self.assertEqual(resolve_g1_settings('landing','+X')[2],'g1_walk_v10_landing_plusx')
  self.assertLess(WEIGHTS['forward_progress'],1)
  self.assertGreater(EVENT_WEIGHTS['success_bonus'],2)
  self.assertNotIn('alive',WEIGHTS)

if __name__=='__main__':unittest.main()
