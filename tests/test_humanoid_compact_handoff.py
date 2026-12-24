import sys,unittest,json,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_compact_handoff_task import (compact_landing_target,receiving_alignment,
 catchup_progress,configure_compact_policy,initialize_compact_actor)
from humanoid_g1_frames import resolve_g1_settings

class CompactHandoffTests(unittest.TestCase):
 def test_foot_target_is_one_to_two_cm_from_liftoff(self):
  origin=torch.tensor([0.,4.,-3.]);capture=torch.tensor([-1.,4.012,8.])
  target=compact_landing_target(capture,origin)
  torch.testing.assert_close(target-origin,torch.tensor([.01,.015,.02]))
  torch.testing.assert_close(compact_landing_target(capture+10,origin+10)-10,target)
 def test_receiving_gate_needs_position_and_momentum(self):
  com=torch.tensor([-.02,.01,.01,.01]);capture=torch.tensor([-.01,-.02,.02,.08])
  vx=torch.tensor([.01,-.03,.03,.2]);heel=torch.zeros(4);front=torch.full((4,),.05)
  self.assertEqual(receiving_alignment(com,capture,heel,front,vx).tolist(),[False,False,True,False])
  torch.testing.assert_close(receiving_alignment(com+7,capture+7,heel+7,front+7,vx),receiving_alignment(com,capture,heel,front,vx))
 def test_catchup_requires_forward_com_motion_and_pays_once(self):
  origin=torch.tensor([.0]);heel=torch.tensor([.02]);best=torch.zeros(1);active=torch.tensor([True])
  best,delta=catchup_progress(origin,origin,heel,active,best);self.assertEqual(delta.item(),0.)
  best,delta=catchup_progress(torch.tensor([-.01]),origin,heel,active,best);self.assertEqual(delta.item(),0.)
  best,delta=catchup_progress(torch.tensor([.025]),origin,heel,torch.tensor([False]),best);self.assertEqual(delta.item(),0.)
  best,delta=catchup_progress(torch.tensor([.025]),origin,heel,active,best);self.assertAlmostEqual(delta.item(),1.)
  _,delta=catchup_progress(torch.tensor([.03]),origin,heel,active,best);self.assertEqual(delta.item(),0.)
 def test_alignment_gate_blocks_early_handoff_and_next_lift(self):
  import test_humanoid_handoff as fixture
  helper=fixture.HandoffTests();task=helper.make_task();e=task.env
  helper.update(task,(.012,0.));e._foot_contact[:]=True;e._touchdown_air_time[0,0]=.1
  with patch.object(task,'receiving_alignment_ready',return_value=torch.tensor([False])):
   for _ in range(12):helper.update(task,(0.,0.));self.assertFalse(task.step_completed.item())
  for _ in range(6):helper.update(task,(0.,0.))
  self.assertTrue(task.step_completed.item())
  task.handoff_complete[:]=True;task.goal[:]=1;task.stance_side[:]=0;task.forward_steps[:]=1;e._foot_contact[0,1]=False
  with patch.object(task,'receiving_alignment_ready',return_value=torch.tensor([False])):
   for _ in range(6):helper.update(task,(0.,.012));self.assertFalse(task.success.item())
 def test_bounded_mean_and_fresh_head_round_trip(self):
  class Policy(torch.nn.Module):
   def __init__(self,n):
    super().__init__();self.actor=torch.nn.Sequential(torch.nn.Linear(n,8),torch.nn.ELU(),torch.nn.Linear(8,6));self.critic=torch.nn.Linear(n,1);self.std=torch.nn.Parameter(torch.ones(6))
  old=Policy(54);new=Policy(56);critic=new.critic.weight.detach().clone()
  runner=SimpleNamespace(device='cpu',alg=SimpleNamespace(policy=new),current_learning_iteration=0)
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'model.pt';model='/tmp/compact_test.usda'
   (p.parent/'task_config.json').write_text(json.dumps({'g1_profile':'transfer','observation_space':54,'model_usd':model}))
   torch.save({'model_state_dict':old.state_dict()},p)
   initialize_compact_actor(runner,p,model)
   torch.testing.assert_close(new.actor[0].weight[:,:54],old.actor[0].weight)
   torch.testing.assert_close(new.critic.weight,critic)
   torch.testing.assert_close(new.actor(torch.randn(5,56)),torch.zeros(5,6))
   torch.testing.assert_close(new.std,torch.full((6,),.5));self.assertEqual(runner.current_learning_iteration,0)
   length=len(new.actor);configure_compact_policy(runner);self.assertEqual(len(new.actor),length)
   with torch.no_grad():new.actor[-2].bias.fill_(10.)
   x=torch.randn(5,56);self.assertTrue((new.actor(x).abs()<=1).all())
   replay=Policy(56);rr=SimpleNamespace(alg=SimpleNamespace(policy=replay));configure_compact_policy(rr)
   replay.load_state_dict(new.state_dict());torch.testing.assert_close(replay.actor(x),new.actor(x))
 def test_distinct_profile(self):self.assertEqual(resolve_g1_settings('compact','+X')[2],'g1_walk_v20_compact_plusx')

if __name__=='__main__':unittest.main()
