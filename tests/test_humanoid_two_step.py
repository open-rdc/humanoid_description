import sys,unittest,json,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from tensordict import TensorDict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_two_step_task import supported_clearance_rate,TwoStepTask,forward_touchdown_candidates,receiving_ready,mirror_two_step_observations,two_step_symmetry_augmentation,initialize_two_step_actor
from humanoid_g1_frames import resolve_g1_settings

class TwoStepTests(unittest.TestCase):
 def task(self):
  t=TwoStepTask.__new__(TwoStepTask);t.total_weight=100.
  for n in ('air','peak_clearance','supported_air','stance_slip','foot_origin','body_origin'):setattr(t,n,torch.zeros(1,2))
  t.previous_contact=torch.ones(1,2,dtype=torch.bool)
  for n in ('last_side','pending_side','landed_side'):setattr(t,n,torch.full((1,),-1,dtype=torch.long))
  for n in ('step_count',):setattr(t,n,torch.zeros(1,dtype=torch.long))
  for n in ('pending_hold','pending_age','pending_slide','two_hold'):setattr(t,n,torch.zeros(1))
  for n in ('success','just_success','step_completed','valid','pending','loaded_step_event'):setattr(t,n,torch.zeros(1,dtype=torch.bool))
  t.goal=torch.zeros(1,dtype=torch.long)
  d=SimpleNamespace(root_pos_w=torch.tensor([[0.,0.,.3]]),root_lin_vel_w=torch.zeros(1,3),projected_gravity_b=torch.tensor([[0.,0.,-1.]]))
  t.env=SimpleNamespace(robot=SimpleNamespace(data=d),_episode_heading=torch.tensor([[1.,0.,0.]]),scene=SimpleNamespace(env_origins=torch.zeros(1,3)),_foot_contact=torch.ones(1,2,dtype=torch.bool),_physical_fall_mask=torch.tensor([False]),step_dt=1/60)
  t.feet=torch.zeros(1,2,3);t.loads=torch.tensor([[50.,50.]]);t.speed=torch.zeros(1,2);t.heights=torch.zeros(1,2)
  t.state=lambda:(t.loads,t.speed,t.heights);t.foot_centers=lambda:t.feet
  return t
 def swing(self,t,side,height=.006):
  t.env._foot_contact[0,side]=False;t.env._foot_contact[0,1-side]=True;t.loads[0,side]=0;t.loads[0,1-side]=100;t.heights[0,side]=height
  for _ in range(7):
   t.feet[0,side,0]+=.005;t.env.robot.data.root_pos_w[0,0]+=.001;t.update_events()
 def land(self,t,side):
  t.env._foot_contact[:]=True;t.loads[:]=torch.tensor([[60.,40.]]) if side==0 else torch.tensor([[40.,60.]])
  t.heights.zero_()
  for _ in range(3):t.update_events()
 def test_standing_never_pays_step(self):
  t=self.task()
  for _ in range(30):t.update_events()
  self.assertEqual(t.step_count.item(),0);self.assertFalse(t.success.item())
 def test_two_alternating_steps_need_load_dwell_and_retention(self):
  t=self.task();self.swing(t,0)
  t.env._foot_contact[:]=True;t.loads[:]=torch.tensor([[60.,40.]]);t.heights.zero_()
  t.update_events();self.assertEqual(t.step_count.item(),0)
  t.update_events();self.assertEqual(t.step_count.item(),0)
  t.update_events();self.assertEqual(t.step_count.item(),1);self.assertFalse(t.success.item())
  self.swing(t,1);self.land(t,1);self.assertEqual(t.step_count.item(),2);self.assertFalse(t.success.item())
  for _ in range(5):t.update_events()
  self.assertTrue(t.success.item());self.assertEqual(t.step_count.item(),2)
 def test_shadow_counter_can_observe_third_but_default_stops_at_two(self):
  for limit,expected in ((2,2),(100,3)):
   t=self.task();t.max_steps=limit
   self.swing(t,0);self.land(t,0);self.swing(t,1);self.land(t,1);self.swing(t,0);self.land(t,0)
   self.assertEqual(t.step_count.item(),expected)
 def test_same_foot_cannot_count_twice(self):
  t=self.task();self.swing(t,0);self.land(t,0);self.swing(t,0);self.land(t,0)
  self.assertEqual(t.step_count.item(),1)
 def test_scrape_below_four_mm_not_step(self):
  t=self.task();self.swing(t,0,height=.002);self.land(t,0);self.assertEqual(t.step_count.item(),0)
 def test_hop_without_stance_support_not_step(self):
  t=self.task();t.env._foot_contact[:]=False;t.loads.zero_();t.heights[:]=.01
  for _ in range(7):t.feet[:,:,0]+=.005;t.env.robot.data.root_pos_w[0,0]+=.001;t.update_events()
  self.land(t,0);self.assertEqual(t.step_count.item(),0)
 def test_contact_loss_cancels_receiving_candidate(self):
  t=self.task();self.swing(t,0);t.env._foot_contact[:]=True;t.loads[:]=torch.tensor([[60.,40.]]);t.heights.zero_();t.update_events()
  t.env._foot_contact[0,0]=False;t.update_events();self.assertEqual(t.pending_side.item(),-1)
  self.land(t,0);self.assertEqual(t.step_count.item(),0)
 def test_low_load_or_sliding_cannot_confirm(self):
  for loads,speed in (([10.,10.],0.),([60.,40.],.1)):
   ready=receiving_ready(torch.ones(1,2,dtype=torch.bool),torch.tensor([loads]),torch.tensor([[speed,0.]]),torch.tensor([0]),100.,torch.tensor([True]))
   self.assertFalse(ready.item())
 def test_mirror_involution_and_tensordict(self):
  x=torch.randn(4,67);y=mirror_two_step_observations(x);torch.testing.assert_close(mirror_two_step_observations(y),x)
  torch.testing.assert_close(y[:,58:60],x[:,58:60].flip(1));torch.testing.assert_close(y[:,66],x[:,66])
  td,_=two_step_symmetry_augmentation(TensorDict({'policy':x},batch_size=[4]));self.assertEqual(td.batch_size,torch.Size([8]))
 def test_actor_padding_preserves_output_and_noise_critic_fresh(self):
  class Policy(torch.nn.Module):
   def __init__(self,n):
    super().__init__();self.actor=torch.nn.Sequential(torch.nn.Linear(n,8),torch.nn.ELU(),torch.nn.Linear(8,6),torch.nn.Tanh());self.critic=torch.nn.Linear(n,1);self.log_std=torch.nn.Parameter(torch.full((6,),-.8))
  old=Policy(58);new=Policy(67);critic=new.critic.weight.detach().clone();runner=SimpleNamespace(device='cpu',alg=SimpleNamespace(policy=new),current_learning_iteration=0)
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'model.pt';model='/tmp/twostep_model.usda';(p.parent/'task_config.json').write_text(json.dumps({'g1_profile':'loadshift','observation_space':58,'model_usd':model}));torch.save({'model_state_dict':old.state_dict()},p)
   initialize_two_step_actor(runner,p,model);x=torch.randn(3,58)
   torch.testing.assert_close(old.actor(x),new.actor(torch.cat((x,torch.randn(3,9)),1)));torch.testing.assert_close(new.log_std,old.log_std);torch.testing.assert_close(new.critic.weight,critic)
   self.assertEqual(runner.current_learning_iteration,0)
 def test_clearance_pays_only_supported_expected_swing(self):
  height=torch.tensor([[.01,0.]]);air=torch.tensor([[.1,0.]]);contact=torch.tensor([[False,True]]);loads=torch.tensor([[0.,100.]]);safe=torch.tensor([True])
  r=supported_clearance_rate(height,air,contact,loads,torch.tensor([1]),100.,safe)
  self.assertGreater(r.item(),0.)
  self.assertEqual(supported_clearance_rate(height,air,contact,loads,torch.tensor([0]),100.,safe).item(),0.)
  self.assertEqual(supported_clearance_rate(height,air,torch.ones_like(contact),loads,torch.tensor([-1]),100.,safe).item(),0.)
  self.assertEqual(supported_clearance_rate(height,air,torch.zeros_like(contact),loads,torch.tensor([-1]),100.,safe).item(),0.)
  self.assertEqual(supported_clearance_rate(height,torch.ones_like(air),contact,loads,torch.tensor([-1]),100.,safe).item(),0.)
 def test_profile_is_separate(self):self.assertEqual(resolve_g1_settings('twostep','+X')[2],'g1_walk_v22_twostep_plusx')

if __name__=='__main__':unittest.main()
