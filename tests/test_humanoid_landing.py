"""Second-step success must require real swing, forward landing and safe support."""
import copy
import json
from pathlib import Path
import sys
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_landing_task import landing_event_step,validate_bank
from humanoid_g1_frames import resolve_g1_settings

class LandingTests(unittest.TestCase):
 def setup_state(self,goals=(0,1)):
  n=len(goals);self.goal=torch.tensor(goals);self.peak=torch.zeros(n);self.pending=torch.zeros(n,dtype=torch.bool);self.hold=torch.zeros(n);self.success=self.pending.clone()
 def step(self,contact,height=(0.,0.),air=(0.,0.),advance=(.02,.02),lead=(.01,.01),safe=True):
  n=len(self.goal)
  def pair(v,dtype=torch.float32):return torch.tensor([v]*n,dtype=dtype)
  out=landing_event_step(pair(contact,torch.bool),self.goal,pair(height),torch.zeros(n,2),pair(air),pair(advance),pair(lead),torch.full((n,),safe),self.peak,self.pending,self.hold,self.success,1/60)
  self.peak,self.pending,self.hold,self.success=out[:4]
  return out[4],out[5]
 def test_initial_contact_and_standing_cannot_succeed(self):
  self.setup_state()
  for _ in range(120):
   valid,event=self.step((True,True))
   self.assertFalse(valid.any());self.assertFalse(event.any())
  self.assertFalse(self.success.any())
 def test_only_requested_side_can_succeed_and_needs_hold(self):
  self.setup_state()
  self.step((False,True),height=(.012,0))
  valid,event=self.step((True,True),air=(.1,0))
  self.assertEqual(valid.tolist(),[True,False]);self.assertFalse(event.any())
  self.step((True,True));_,event=self.step((True,True))
  self.assertEqual(event.tolist(),[True,False])
  for _ in range(10):
   valid,event=self.step((True,True),air=(.1,0))
   self.assertFalse(valid.any());self.assertFalse(event.any())
 def test_both_goals_are_symmetric(self):
  for goal in (0,1):
   self.setup_state((goal,));c=[True,True];c[goal]=False;h=[0.,0.];h[goal]=.012
   self.step(c,height=h);a=[0.,0.];a[goal]=.1
   self.step((True,True),air=a);self.step((True,True));_,event=self.step((True,True))
   self.assertTrue(event.item())
 def test_chatter_low_clearance_backward_or_no_lead_rejected(self):
  for field,value in [('air',(.016,0)),('height',(.002,0)),('advance',(-.01,.02)),('lead',(-.01,.01)),('safe',False)]:
   with self.subTest(field=field):
    self.setup_state((0,));self.step((False,True),height=value if field=='height' else (.012,0))
    kw={field:value} if field!='height' else {}
    valid,event=self.step((True,True),**({'air':(.1,0)}|kw))
    self.assertFalse(valid.any());self.assertFalse(event.any())
 def test_airborne_other_foot_and_lost_support_cancel_success(self):
  self.setup_state((0,));self.step((False,True),height=(.012,0))
  valid,_=self.step((True,False),air=(.1,0));self.assertFalse(valid.any())
  self.setup_state((0,));self.step((False,True),height=(.012,0));self.step((True,True),air=(.1,0))
  self.step((True,True),safe=False)
  for _ in range(5):self.step((True,True))
  self.assertFalse(self.success.any())
 def test_real_bank_and_profile(self):
  path=Path(__file__).resolve().parents[1]/'experiments/g1_walk_v10_landing_plusx/landing_states.json'
  bank=json.loads(path.read_text());validate_bank(bank)
  self.assertEqual(len(bank['states']),12)
  self.assertEqual(resolve_g1_settings('landing','+X')[2],'g1_walk_v10_landing_plusx')
  for mutation in ('quaternion','nan','same_side','action'):
   bad=copy.deepcopy(bank);s=bad['states'][0]
   if mutation=='quaternion':s['root_state'][3:7]=[0]*4
   elif mutation=='nan':s['joint_vel'][0]=float('nan')
   elif mutation=='same_side':s['goal_swing_side']=s['landed_side']
   else:s['raw_actions'][0]=2
   with self.assertRaises(ValueError):validate_bank(bad)

if __name__=='__main__':unittest.main()
