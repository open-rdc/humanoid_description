import sys,unittest,math
from pathlib import Path
from types import SimpleNamespace
import torch
from tensordict import TensorDict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_loadshift_control import static_motor_torques,desired_share,roll_load_feedback
from humanoid_loadshift_task import loadshift_qualified,mirror_loadshift_observations,loadshift_symmetry_augmentation,configure_loadshift_policy
from humanoid_g1_frames import resolve_g1_settings

class LoadShiftTests(unittest.TestCase):
 def test_static_moment_sign_units_and_translation(self):
  com=torch.tensor([[[.1,0.,0.]]]);pivot=torch.zeros(1,1,3);axis=torch.tensor([[[0.,1.,0.]]]);mass=torch.tensor([[2.]])
  mask=torch.tensor([[True]]);point=torch.zeros(1,1,3);share=torch.ones(1,1)
  tau=static_motor_torques(com,pivot,axis,mass,mask,point,share,mask)
  torch.testing.assert_close(tau,torch.tensor([[-1.962]]))
  torch.testing.assert_close(static_motor_torques(com+7,pivot+7,axis,mass,mask,point+7,share,mask),tau)
 def test_contact_under_com_balances_gravity(self):
  com=torch.tensor([[[.1,0.,0.]]]);p=torch.zeros(1,1,3);a=torch.tensor([[[0.,1.,0.]]]);m=torch.tensor([[2.]]);mask=torch.tensor([[True]])
  torch.testing.assert_close(static_motor_torques(com,p,a,m,mask,com,torch.ones(1,1),mask),torch.zeros(1,1))
 def test_target_ramps_without_overshoot(self):
  t=torch.tensor([0.,.5,1.,2.]);torch.testing.assert_close(desired_share(t),torch.tensor([.5,.675,.85,.85]))
 def test_feedback_sign_mirror_and_bound(self):
  left=roll_load_feedback(torch.tensor([0]),torch.tensor([.85]),torch.tensor([.5]))
  right=roll_load_feedback(torch.tensor([1]),torch.tensor([.85]),torch.tensor([.5]))
  self.assertLess(left[0,0],0);torch.testing.assert_close(left.flip(1),right)
  self.assertTrue((roll_load_feedback(torch.tensor([0]),torch.tensor([10.]),torch.tensor([0.])).abs()<=.06).all())
 def test_observation_mirror_and_tensordict(self):
  x=torch.randn(3,58);y=mirror_loadshift_observations(x)
  torch.testing.assert_close(mirror_loadshift_observations(y),x)
  torch.testing.assert_close(y[:,48],1-x[:,48]);torch.testing.assert_close(y[:,56],x[:,56])
  td,_=loadshift_symmetry_augmentation(TensorDict({'policy':x},batch_size=[3]));self.assertEqual(td.batch_size,torch.Size([6]))
 def test_success_needs_real_load_and_low_motion(self):
  args=[torch.tensor([[True,True]]),torch.tensor([[90.,10.]]),torch.zeros(1,2),torch.zeros(1,2),torch.tensor([0]),100.,torch.tensor([.3]),torch.tensor([-1.]),torch.zeros(1),torch.zeros(1),torch.tensor([False])]
  self.assertTrue(loadshift_qualified(*args).item())
  for index,value in ((1,torch.tensor([[50.,50.]])),(1,torch.tensor([[9.,1.]])),(2,torch.tensor([[.1,0.]])),(3,torch.tensor([[0.,.01]])),(6,torch.tensor([.25])),(8,torch.tensor([-.1])),(10,torch.tensor([True]))):
   altered=args.copy();altered[index]=value;self.assertFalse(loadshift_qualified(*altered).item())
 def test_fresh_bounded_policy_checkpoint_roundtrip(self):
  class P(torch.nn.Module):
   def __init__(self):
    super().__init__();self.actor=torch.nn.Sequential(torch.nn.Linear(58,8),torch.nn.ELU(),torch.nn.Linear(8,6));self.std=torch.nn.Parameter(torch.ones(6))
  p=P();r=SimpleNamespace(alg=SimpleNamespace(policy=p));configure_loadshift_policy(r,fresh=True)
  x=torch.randn(4,58);torch.testing.assert_close(p.actor(x),torch.zeros(4,6));torch.testing.assert_close(p.std,torch.full((6,),.35))
  with torch.no_grad():p.actor[-2].bias.fill_(1.)
  replay=P();configure_loadshift_policy(SimpleNamespace(alg=SimpleNamespace(policy=replay)));replay.load_state_dict(p.state_dict());torch.testing.assert_close(replay.actor(x),p.actor(x))
 def test_distinct_task_profile(self):self.assertEqual(resolve_g1_settings('loadshift','+X')[2],'g1_walk_v21_loadshift_plusx')

if __name__=='__main__':unittest.main()
