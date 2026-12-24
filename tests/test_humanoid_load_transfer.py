"""Contact alone must never authorize the next swing before receiving load."""
import sys,unittest,json,tempfile
from pathlib import Path
from types import SimpleNamespace
import torch
from tensordict import TensorDict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_load_transfer_task import transfer_event_step,mirror_transfer_observations,transfer_symmetry_augmentation,initialize_transfer_actor
from humanoid_g1_frames import resolve_g1_settings

class TransferTests(unittest.TestCase):
 def setup_state(self,goal=0):
  self.goal=torch.tensor([goal]);self.peak=torch.zeros(1);self.pending=torch.zeros(1,dtype=torch.bool);self.hold=torch.zeros(1);self.missing=torch.zeros(1)
 def step(self,contact=(True,True),height=(0.,0.),air=(0.,0.),loads=(70.,20.),speed=(0.,0.),safe=True):
  pair=lambda x,dtype=torch.float32:torch.tensor([x],dtype=dtype)
  out=transfer_event_step(pair(contact,torch.bool),self.goal,pair(height),pair(air),pair((.02,.02)),pair((.01,.01)),torch.tensor([safe]),pair(loads),pair(speed),self.peak,self.pending,self.hold,90.,1/60,self.missing)
  self.peak,self.pending,self.hold=out[:3];self.missing=out[-1];return out
 def land(self):
  self.step((False,True),(.012,0.));return self.step(air=(.1,0))
 def test_initial_loaded_standing_cannot_complete_step(self):
  self.setup_state()
  for _ in range(120):self.assertFalse(self.step()[4].item())
 def test_touching_both_feet_without_load_transfer_is_insufficient(self):
  self.setup_state();self.step((False,True),(.012,0.));self.step(air=(.1,0),loads=(45.,45.))
  for _ in range(10):self.assertFalse(self.step(loads=(45.,45.))[4].item())
  self.assertTrue(self.pending.item());self.assertEqual(self.hold.item(),0)
 def test_receiving_load_must_persist_fifty_ms(self):
  self.setup_state();self.land();self.assertFalse(self.step()[4].item());self.assertTrue(self.step()[4].item())
  for _ in range(5):self.assertFalse(self.step()[4].item())
 def test_unloaded_both_feet_or_sliding_reset_load_timer(self):
  for kw in ({'loads':(7.,1.)},{'speed':(.1,0.)},{'loads':(45.,45.)}):
   self.setup_state();self.land();self.step(**kw);self.assertEqual(self.hold.item(),0)
   for _ in range(2):self.assertFalse(self.step()[4].item())
   self.assertTrue(self.step()[4].item())
 def test_receiving_foot_contact_loss_cancels_attempt(self):
  self.setup_state();self.land()
  for _ in range(4):self.step(contact=(False,True))
  self.assertFalse(self.pending.item())
  for _ in range(5):self.assertFalse(self.step()[4].item())
 def test_old_foot_can_unload_once_receiving_foot_is_carrying(self):
  self.setup_state();self.land();self.step(contact=(True,False),loads=(90.,0.))
  self.assertTrue(self.step(contact=(True,False),loads=(90.,0.))[4].item())
 def test_right_goal_has_symmetric_load_rule(self):
  self.setup_state(goal=1);self.step((True,False),(0.,.012));self.step(air=(0,.1),loads=(20.,70.));self.step(loads=(20.,70.))
  self.assertTrue(self.step(loads=(20.,70.))[4].item())
 def test_mirror_retains_pending_and_hold(self):
  x=torch.randn(4,54);y=mirror_transfer_observations(x);torch.testing.assert_close(mirror_transfer_observations(y),x);torch.testing.assert_close(y[:,52:],x[:,52:])
  td,_=transfer_symmetry_augmentation(TensorDict({'policy':x},batch_size=[4]));self.assertEqual(td.batch_size,torch.Size([8]))
 def test_actor_expansion_preserves_previous_policy_output(self):
  class Policy(torch.nn.Module):
   def __init__(self,n):
    super().__init__();self.actor=torch.nn.Sequential(torch.nn.Linear(n,6));self.critic=torch.nn.Linear(n,1);self.log_std=torch.nn.Parameter(torch.zeros(6))
  old=Policy(52);new=Policy(54);critic=new.critic.weight.detach().clone();runner=SimpleNamespace(device='cpu',alg=SimpleNamespace(policy=new),current_learning_iteration=0)
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'model.pt';model='/tmp/transfer_model.usda';(Path(tmp)/'task_config.json').write_text(json.dumps({'g1_profile':'catch','observation_space':52,'model_usd':model}));torch.save({'model_state_dict':old.state_dict()},p)
   initialize_transfer_actor(runner,p,model);x=torch.randn(4,52)
   torch.testing.assert_close(old.actor(x),new.actor(torch.cat((x,torch.randn(4,2)),1)));torch.testing.assert_close(new.critic.weight,critic);self.assertEqual(runner.current_learning_iteration,0)
 def test_separate_profile(self):self.assertEqual(resolve_g1_settings('transfer','+X')[2],'g1_walk_v17_transfer_plusx')


 def test_retention_rewards_once_and_does_not_penalize_later_release(self):
  from humanoid_load_transfer_task import retention_step
  age=torch.zeros(1);hold=age.clone();paid=torch.tensor([False]);lost=paid.clone();has=torch.tensor([True]);good=torch.tensor([True]);rewards=0
  for _ in range(6):
   age,hold,paid,lost,event,fail=retention_step(age,hold,paid,lost,has,good,1/60);rewards+=int(event.item());self.assertFalse(fail.item())
  self.assertEqual(rewards,1)
  for _ in range(3):
   age,hold,paid,lost,event,fail=retention_step(age,hold,paid,lost,has,torch.tensor([False]),1/60);self.assertFalse(event.item());self.assertFalse(fail.item())
 def test_early_support_loss_is_paid_only_once(self):
  from humanoid_load_transfer_task import retention_step
  age=torch.zeros(1);hold=age.clone();paid=torch.tensor([False]);lost=paid.clone();events=0
  for _ in range(5):
   age,hold,paid,lost,event,fail=retention_step(age,hold,paid,lost,torch.tensor([True]),torch.tensor([False]),1/60);events+=int(fail.item())
  self.assertEqual(events,1)


 def test_brief_contact_dropout_keeps_candidate_but_restarts_hold(self):
  self.setup_state();self.land();self.step(contact=(False,True))
  self.assertTrue(self.pending.item());self.assertEqual(self.hold.item(),0)
  for _ in range(2):self.assertFalse(self.step()[4].item())
  self.assertTrue(self.step()[4].item())

if __name__=='__main__':unittest.main()
