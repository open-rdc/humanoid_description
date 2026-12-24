import sys,unittest,json,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from tensordict import TensorDict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_sustain_task import SustainTask,milestone_once,initialize_sustain_actor,mirror_sustain_observations,sustain_symmetry_augmentation
from humanoid_g1_frames import resolve_g1_settings

class SustainTests(unittest.TestCase):
 def test_six_loaded_steps_do_not_terminate_and_milestone_pays_once(self):
  import test_humanoid_two_step as fixture
  h=fixture.TwoStepTests();base=h.task();t=SustainTask.__new__(SustainTask);vars(t).update(vars(base));t.max_steps=10000
  t.milestone_paid=torch.zeros(1,dtype=torch.bool);t.milestone_event=t.milestone_paid.clone();events=[]
  def update():
   SustainTask.update_events(t);events.append(t.milestone_event.item());self.assertFalse(t.success.item())
  t.update_events=update
  for side in (0,1,0,1,0,1):
   h.swing(t,side);h.land(t,side)
   for _ in range(6):t.update_events()
  self.assertEqual(t.step_count.item(),6);self.assertTrue(t.milestone_paid.item());self.assertEqual(sum(events),1)
 def test_latched_milestone_cannot_pay_on_repeated_hold(self):
  paid=torch.tensor([False]);events=0
  for condition in (False,True,True,False,True):
   event,paid=milestone_once(torch.tensor([condition]),paid);events+=event.item()
  self.assertEqual(events,1);self.assertTrue(paid.item())
 def test_prefix_observations_remain_identical(self):
  t=SustainTask.__new__(SustainTask);t.step_count=torch.tensor([0,6]);t.milestone_paid=torch.tensor([False,True]);prefix=torch.randn(2,29)
  with patch('humanoid_four_step_task.FourStepTask.observation_features',return_value=prefix):x=t.observation_features()
  torch.testing.assert_close(x[:,:29],prefix);torch.testing.assert_close(x[:,29:],torch.tensor([[0.,0.],[.5,1.]]))
 def test_mirror_and_tensordict(self):
  x=torch.randn(3,69);y=mirror_sustain_observations(x);torch.testing.assert_close(mirror_sustain_observations(y),x);torch.testing.assert_close(y[:,67:],x[:,67:])
  td,_=sustain_symmetry_augmentation(TensorDict({'policy':x},batch_size=[3]));self.assertEqual(td.batch_size,torch.Size([6]))
 def test_actor_and_noise_preserved_with_fresh_critic(self):
  class P(torch.nn.Module):
   def __init__(self,n):
    super().__init__();self.actor=torch.nn.Sequential(torch.nn.Linear(n,8),torch.nn.ELU(),torch.nn.Linear(8,6),torch.nn.Tanh());self.critic=torch.nn.Linear(n,1);self.log_std=torch.nn.Parameter(torch.full((6,),-.8))
  old=P(67);new=P(69);critic=new.critic.weight.detach().clone();runner=SimpleNamespace(device='cpu',alg=SimpleNamespace(policy=new),current_learning_iteration=0)
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'model.pt';model='/tmp/sustain_test.usda';(p.parent/'task_config.json').write_text(json.dumps({'g1_profile':'fourstep','observation_space':67,'model_usd':model}));torch.save({'model_state_dict':old.state_dict()},p)
   initialize_sustain_actor(runner,p,model);x=torch.randn(4,67);torch.testing.assert_close(old.actor(x),new.actor(torch.cat((x,torch.randn(4,2)),1)))
   torch.testing.assert_close(new.critic.weight,critic);torch.testing.assert_close(new.log_std,old.log_std);self.assertEqual(runner.current_learning_iteration,0)
 def test_distinct_profile(self):self.assertEqual(resolve_g1_settings('sustain','+X')[2],'g1_walk_v24_sustain_plusx')

if __name__=='__main__':unittest.main()
