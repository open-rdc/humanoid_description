import sys,unittest,tempfile,json
from pathlib import Path
from types import SimpleNamespace
import torch
from unittest.mock import patch
from tensordict import TensorDict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_handoff_task import (HandoffTask,handoff_progress,next_lift_progress,mirror_handoff_observations,
 handoff_symmetry_augmentation,initialize_handoff_actor,SETTINGS)
from humanoid_g1_frames import resolve_g1_settings

class HandoffTests(unittest.TestCase):
 def test_requires_consecutive_double_contact_load_proof(self):
  hold=torch.zeros(1)
  for _ in range(5):
   hold,done=handoff_progress(hold,torch.tensor([True]),1/60);self.assertFalse(done.item())
  hold,done=handoff_progress(hold,torch.tensor([False]),1/60)
  self.assertFalse(done.item());self.assertEqual(hold.item(),0.)
  for _ in range(6):hold,done=handoff_progress(hold,torch.tensor([True]),1/60)
  self.assertTrue(done.item())
 def test_next_lift_requires_fifty_ms_and_restarts_on_contact(self):
  hold=torch.zeros(1)
  for _ in range(2):
   hold,done=next_lift_progress(hold,torch.tensor([True]),1/60);self.assertFalse(done.item())
  hold,done=next_lift_progress(hold,torch.tensor([False]),1/60);self.assertEqual(hold.item(),0.)
  for _ in range(3):hold,done=next_lift_progress(hold,torch.tensor([True]),1/60)
  self.assertTrue(done.item())
 def test_observation_mirror_is_involution(self):
  x=torch.randn(4,56);y=mirror_handoff_observations(x)
  torch.testing.assert_close(mirror_handoff_observations(y),x)
  torch.testing.assert_close(y[:,54:],x[:,54:])
  td,_=handoff_symmetry_augmentation(TensorDict({'policy':x},batch_size=[4]));self.assertEqual(td.batch_size,torch.Size([8]))
 def test_actor_output_preserved_and_critic_fresh(self):
  class Policy(torch.nn.Module):
   def __init__(self,n):
    super().__init__();self.actor=torch.nn.Sequential(torch.nn.Linear(n,6));self.critic=torch.nn.Linear(n,1);self.log_std=torch.nn.Parameter(torch.zeros(6))
  old=Policy(54);new=Policy(56);critic=new.critic.weight.detach().clone()
  runner=SimpleNamespace(device='cpu',alg=SimpleNamespace(policy=new),current_learning_iteration=0)
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'model.pt';model='/tmp/handoff_model.usda'
   (Path(t)/'task_config.json').write_text(json.dumps({'g1_profile':'transfer','observation_space':54,'model_usd':model}))
   torch.save({'model_state_dict':old.state_dict()},p);initialize_handoff_actor(runner,p,model,head_scale=1.)
   x=torch.randn(3,54);torch.testing.assert_close(old.actor(x),new.actor(torch.cat((x,torch.randn(3,2)),1)))
   torch.testing.assert_close(new.critic.weight,critic);self.assertEqual(runner.current_learning_iteration,0)
   initialize_handoff_actor(runner,p,model,head_scale=.3)
   torch.testing.assert_close(.3*old.actor(x),new.actor(torch.cat((x,torch.randn(3,2)),1)))
   torch.testing.assert_close(new.critic.weight,critic)
 def test_distinct_curriculum_not_walking_claim(self):
  self.assertEqual(resolve_g1_settings('handoff','+X')[2],'g1_walk_v19_handoff_plusx')
  self.assertFalse(SETTINGS['success_is_continuous_walk']);self.assertFalse(SETTINGS['added_penalties'])


 def make_task(self):
  task=HandoffTask.__new__(HandoffTask)
  task.total_weight=90.
  for name in ('peak','hold','contact_missing','transfer_quality','next_air_hold','handoff_best','next_air_best','handoff_delta','next_air_delta'):
   setattr(task,name,torch.zeros(1))
  for name in ('pending','valid','just_success','load_ready','transfer_phase','contact_lost','step_completed','success','handoff_complete','next_lift_event'):
   setattr(task,name,torch.zeros(1,dtype=torch.bool))
  task.goal=torch.zeros(1,dtype=torch.long);task.stance_side=torch.full((1,),-1,dtype=torch.long);task.forward_steps=torch.zeros(1,dtype=torch.long)
  data=SimpleNamespace(root_pos_w=torch.tensor([[0.,0.,.31]]),projected_gravity_b=torch.tensor([[0.,0.,-1.]]),root_lin_vel_w=torch.zeros(1,3),body_link_pos_w=torch.zeros(1,2,3),body_link_lin_vel_w=torch.zeros(1,2,3),body_link_ang_vel_w=torch.zeros(1,2,3))
  sensors=[]
  for load in (70.,20.):
   f=torch.zeros(1,1,1,3);f[...,2]=load
   sensors.append(SimpleNamespace(data=SimpleNamespace(contact_pos_w=torch.zeros(1,1,1,3),force_matrix_w=f)))
  task.env=SimpleNamespace(robot=SimpleNamespace(data=data),_foot_sensors=sensors,_feet_ids=[0,1],scene=SimpleNamespace(env_origins=torch.zeros(1,3)),_physical_fall_mask=torch.tensor([False]),_foot_contact=torch.tensor([[False,True]]),_touchdown_air_time=torch.tensor([[0.,0.]]),_foot_forward_advance=torch.tensor([[.02,.02]]),_landing_lead=torch.tensor([[.01,.01]]),step_dt=1/60)
  return task
 def update(self,task,heights):
  with patch('humanoid_handoff_task.sole_heights',return_value=torch.tensor([heights])),patch('humanoid_handoff_task.contact_point_velocity',return_value=(torch.zeros(1,2,3),torch.ones(1,2,dtype=torch.bool))):
   task.update_events()
 def test_full_handoff_then_opposite_lift_sequence(self):
  task=self.make_task();e=task.env
  self.update(task,(.012,0.));e._foot_contact[:]=True;e._touchdown_air_time[0,0]=.1
  for _ in range(5):
   self.update(task,(0.,0.));self.assertFalse(task.step_completed.item())
  self.update(task,(0.,0.));self.assertTrue(task.step_completed.item());self.assertFalse(task.success.item())
  # Apply the goal/stance transition performed by the inherited reward.
  task.handoff_complete[:]=True;task.goal[:]=1;task.stance_side[:]=0;task.forward_steps[:]=1
  e._foot_contact[0,1]=False
  for _ in range(2):
   self.update(task,(0.,.012));self.assertFalse(task.success.item())
  self.update(task,(0.,.012));self.assertTrue(task.success.item())
 def test_early_old_foot_lift_cannot_confirm_handoff(self):
  task=self.make_task();e=task.env
  self.update(task,(.012,0.));e._foot_contact[:]=True;e._touchdown_air_time[0,0]=.1
  self.update(task,(0.,0.));e._foot_contact[0,1]=False
  for _ in range(12):
   self.update(task,(0.,.012));self.assertFalse(task.step_completed.item());self.assertFalse(task.success.item())
 def test_falling_waist_cannot_earn_supported_next_lift(self):
  task=self.make_task();task.handoff_complete[:]=True;task.stance_side[:]=0;task.goal[:]=1;task.forward_steps[:]=1
  task.env._foot_contact[:]=torch.tensor([[True,False]])
  for kind in ('descent','height'):
   task.env.robot.data.root_pos_w[0,2]=.31 if kind=='descent' else .27
   task.env.robot.data.root_lin_vel_w[0,2]=-.2 if kind=='descent' else 0.
   for _ in range(4):
    self.update(task,(0.,.012));self.assertFalse(task.success.item())

if __name__=='__main__':unittest.main()
