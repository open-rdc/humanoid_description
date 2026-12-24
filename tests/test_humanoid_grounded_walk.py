"""Prepared starts and successful alternating steps must not reset physics."""
import copy,json,sys,unittest
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_grounded_walk_task import alternating_step_transition,SETTINGS
from humanoid_landing_task import validate_bank
from humanoid_g1_frames import resolve_g1_settings

class GroundedWalkTests(unittest.TestCase):
 def test_only_completed_steps_change_goal_and_count(self):
  goal=torch.tensor([0,1]);count=torch.zeros(2,dtype=torch.long)
  next_goal,count,bonus=alternating_step_transition(goal,count,torch.tensor([True,False]))
  self.assertEqual(next_goal.tolist(),[1,1]);self.assertEqual(count.tolist(),[1,0]);self.assertEqual(bonus.tolist(),[1.,0.])
  next_goal,count,bonus=alternating_step_transition(next_goal,count,torch.tensor([True,True]))
  self.assertEqual(next_goal.tolist(),[0,0]);self.assertEqual(count.tolist(),[2,1]);self.assertEqual(bonus.tolist(),[2.,1.])
 def test_later_steps_have_bounded_larger_credit(self):
  _,count,bonus=alternating_step_transition(torch.tensor([0]),torch.tensor([7]),torch.tensor([True]))
  self.assertEqual(count.item(),8);self.assertEqual(bonus.item(),3)
 def test_real_bank_has_loaded_support_free_low_velocity_starts(self):
  path=Path(__file__).resolve().parents[1]/'experiments/g1_walk_v14_grounded_plusx/landing_states.json'
  bank=json.loads(path.read_text());validate_bank(bank);self.assertEqual(len(bank['states']),16)
  self.assertEqual(sum(s['goal_swing_side']==0 for s in bank['states']),8)
  for mutation in ('support','contact','speed','load'):
   bad=copy.deepcopy(bank);s=bad['states'][0]
   if mutation=='support':s['support_released']=False
   elif mutation=='contact':s['foot_contact'][0]=False
   elif mutation=='speed':s['root_state'][7]=.3
   else:s['normal_forces_n'][0]=0
   with self.assertRaises(ValueError):validate_bank(bad)
 def test_separate_profile_and_no_support_in_learning(self):
  self.assertEqual(resolve_g1_settings('grounded','+X')[2],'g1_walk_v14_grounded_plusx')
  self.assertFalse(SETTINGS['support_during_learning']);self.assertEqual(SETTINGS['episode_length_s'],4)

if __name__=='__main__':unittest.main()
