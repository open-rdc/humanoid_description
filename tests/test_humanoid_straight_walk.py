import sys,unittest
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_straight_walk_task import directional_terms
class StraightRewardTests(unittest.TestCase):
 def rates(self,vx=0.,vy=0.,offset=0.,cos=1.,safe=True,bearing=True):
  vals=[torch.tensor([v]) for v in (vx,vy,offset,cos,safe,bearing,3.)]
  return directional_terms(*vals)
 def score(self,**kwargs):return sum(self.rates(**kwargs).values()).item()
 def test_standing_cannot_receive_forward_or_tracking_reward(self):
  r=self.rates();self.assertEqual(r['forward'].item(),0);self.assertEqual(r['velocity_tracking'].item(),0);self.assertLess(sum(r.values()),0)
 def test_forward_preferred_to_backward_and_standing(self):
  self.assertGreater(self.score(vx=.12),self.score());self.assertGreater(self.score(),self.score(vx=-.12))
 def test_lateral_and_heading_penalized(self):
  straight=self.score(vx=.12)
  for k,v in [('vy',.15),('offset',.3),('cos',0.)]:self.assertLess(self.score(vx=.12,**{k:v}),straight)
 def test_mirrored_motion_scores_identically(self):
  self.assertAlmostEqual(self.score(vx=.12,vy=.1,offset=.2,cos=.8),self.score(vx=.12,vy=-.1,offset=-.2,cos=.8))
 def test_airborne_and_fallen_cannot_receive_positive_progress(self):
  for kw in ({'bearing':False},{'safe':False}):
   r=self.rates(vx=.12,**kw);self.assertEqual(r['forward'].item(),0);self.assertEqual(r['velocity_tracking'].item(),0)
if __name__=='__main__':unittest.main()
