import sys,unittest,math
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_role_limits import limit_role_targets

class RoleLimitTests(unittest.TestCase):
 def test_only_loaded_side_gets_stance_knee_bound(self):
  target=torch.tensor([[0.,0.,0.,0.,.5,.5]])
  out,gate=limit_role_targets(target,target,torch.zeros(6),torch.tensor([[90.,0.]]),90.,torch.full((1,6),10.),torch.full((1,6),10.),torch.tensor([.3]),torch.tensor([10.]),1.,10.)
  self.assertAlmostEqual(out[0,4].item(),.3,places=6);self.assertEqual(out[0,5].item(),.5)
  torch.testing.assert_close(gate,torch.tensor([[1.,0.]]))
 def test_swing_pitch_and_stance_roll_do_not_cross_sides(self):
  target=torch.full((1,6),.4);stance=torch.full((1,6),10.);swing=stance.clone();stance[:,:2]=.1;swing[:,2:4]=.2
  out,_=limit_role_targets(target,target,torch.zeros(6),torch.tensor([[90.,0.]]),90.,stance,swing,torch.tensor([10.]),torch.tensor([10.]),1.,10.)
  torch.testing.assert_close(out,torch.tensor([[.1,.4,.4,.2,.4,.4]]))
 def test_guard_entry_respects_original_slew(self):
  previous=torch.full((1,6),.5);target=previous.clone()
  out,_=limit_role_targets(target,previous,torch.zeros(6),torch.tensor([[90.,90.]]),90.,torch.zeros(1,6),torch.zeros(1,6),torch.tensor([0.]),torch.tensor([0.]),1/60,2.5)
  self.assertTrue(((out-previous).abs()<=2.5/60+1e-7).all())
 def test_baseline_is_exact_and_joint_nominals_are_preserved(self):
  previous=torch.randn(4,6);target=previous+(torch.rand(4,6)-.5)*.02
  out,_=limit_role_targets(target,previous,torch.zeros(6),torch.rand(4,2)*90,90.,torch.full((4,6),100.),torch.full((4,6),100.),torch.full((4,),100.),torch.full((4,),100.),1/60,2.5)
  torch.testing.assert_close(out,target)

if __name__=='__main__':unittest.main()
