"""A touchdown must be followed by 200 ms consecutive stable loaded support."""
import unittest,sys,tempfile,json
from pathlib import Path
from types import SimpleNamespace
import torch
from tensordict import TensorDict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_landing_settle_task import (settled_landing_step,stable_landing_mask,
 mirror_settle_observations,settle_symmetry_augmentation,initialize_settle_actor)
from humanoid_g1_frames import resolve_g1_settings

class SettleTests(unittest.TestCase):
 def setup_state(self):
  self.goal=torch.tensor([0]);self.peak=torch.zeros(1);self.pending=torch.zeros(1,dtype=torch.bool);self.hold=torch.zeros(1);self.success=self.pending.clone()
 def step(self,contact=(True,True),height=(0.,0.),air=(0.,0.),stable=True,safe=True):
  pair=lambda v,dtype=torch.float32:torch.tensor([v],dtype=dtype)
  out=settled_landing_step(pair(contact,torch.bool),self.goal,pair(height),pair(air),pair((.02,.02)),pair((.01,.01)),torch.tensor([safe]),torch.tensor([stable]),self.peak,self.pending,self.hold,self.success,1/60)
  self.peak,self.pending,self.hold,self.success=out[:4]
  return out[4],out[5]
 def land(self):
  self.step((False,True),(.015,0.));return self.step(air=(.1,0.))
 def test_fifty_ms_is_not_success_but_two_hundred_is(self):
  self.setup_state();self.land()
  for _ in range(2):self.step()
  self.assertAlmostEqual(self.hold.item(),.05,places=6);self.assertFalse(self.success.item())
  for _ in range(8):self.step()
  self.assertFalse(self.success.item())
  _,event=self.step();self.assertTrue(event.item());self.assertTrue(self.success.item())
  for _ in range(3):self.assertFalse(self.step()[1].item())
 def test_initial_double_support_never_starts_attempt(self):
  self.setup_state()
  for _ in range(60):self.step()
  self.assertFalse(self.pending.item());self.assertFalse(self.success.item());self.assertEqual(self.hold.item(),0)
 def test_motion_violation_resets_consecutive_timer(self):
  self.setup_state();self.land()
  for _ in range(8):self.step()
  self.step(stable=False);self.assertEqual(self.hold.item(),0);self.assertTrue(self.pending.item())
  for _ in range(11):self.step()
  self.assertFalse(self.success.item());self.assertTrue(self.step()[1].item())
 def test_contact_loss_or_unsafe_pose_cancel_attempt(self):
  for field in ('contact','safe'):
   self.setup_state();self.land();self.step(**({'contact':(True,False)} if field=='contact' else {'safe':False}))
   self.assertFalse(self.pending.item())
   for _ in range(20):self.step()
   self.assertFalse(self.success.item())
 def test_stability_rejects_sliding_impact_rotation_and_unloaded_foot(self):
  args=dict(contact=torch.tensor([[True,True]]),valid_point=torch.tensor([[True,True]]),normal_forces=torch.tensor([[45.,45.]]),slip=torch.zeros(1,2),angular=torch.zeros(1,3),velocity=torch.tensor([[.2,0.,0.]]),total_weight=90.)
  self.assertTrue(stable_landing_mask(**args).item())
  for field,index,value in [('slip',0,.06),('angular',1,1.1),('velocity',2,.11),('velocity',1,.09),('velocity',0,.36),('normal_forces',0,3.)]:
   altered={k:v.clone() if isinstance(v,torch.Tensor) else v for k,v in args.items()};altered[field][0,index]=value
   self.assertFalse(stable_landing_mask(**altered).item(),field)
  args['valid_point'][0,0]=False;self.assertFalse(stable_landing_mask(**args).item())
 def test_settle_symmetry_preserves_attempt_and_hold_features(self):
  x=torch.randn(4,48);y=mirror_settle_observations(x)
  torch.testing.assert_close(mirror_settle_observations(y),x);torch.testing.assert_close(x[:,46:],y[:,46:])
  td,_=settle_symmetry_augmentation(TensorDict({'policy':x},batch_size=[4]))
  self.assertEqual(td.batch_size,torch.Size([8]))
 def test_input_padding_preserves_actor_output_and_critic(self):
  class Policy(torch.nn.Module):
   def __init__(self,n):
    super().__init__();self.actor=torch.nn.Sequential(torch.nn.Linear(n,6));self.critic=torch.nn.Linear(n,1);self.log_std=torch.nn.Parameter(torch.zeros(6))
  source=Policy(46);target=Policy(48);old_critic=target.critic.weight.detach().clone()
  runner=SimpleNamespace(device='cpu',alg=SimpleNamespace(policy=target),current_learning_iteration=0)
  with tempfile.TemporaryDirectory() as temp:
   path=Path(temp)/'model.pt';model='/tmp/test_approved_settle.usda'
   (Path(temp)/'task_config.json').write_text(json.dumps({'g1_profile':'grip','observation_space':46,'model_usd':model}))
   torch.save({'model_state_dict':source.state_dict()},path);initialize_settle_actor(runner,path,model)
   x=torch.randn(4,46);extra=torch.randn(4,2)
   torch.testing.assert_close(source.actor(x),target.actor(torch.cat((x,extra),1)))
   torch.testing.assert_close(target.critic.weight,old_critic);self.assertEqual(runner.current_learning_iteration,0)
 def test_profiles_remain_separate(self):
  self.assertEqual(resolve_g1_settings('settle','+X')[2],'g1_walk_v13_settle_plusx')
  self.assertEqual(resolve_g1_settings('grip','+X')[2],'g1_walk_v12_grip_plusx')

if __name__=='__main__':unittest.main()
