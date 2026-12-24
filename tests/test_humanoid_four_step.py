import sys,unittest,json,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_four_step_task import FourStepTask,receiving_progress_quality,initialize_four_step_actor
from humanoid_g1_frames import resolve_g1_settings

class FourStepTests(unittest.TestCase):
 def test_no_early_stop_at_two_or_three_steps(self):
  import test_humanoid_two_step as fixture
  helper=fixture.TwoStepTests();base=helper.task();task=FourStepTask.__new__(FourStepTask);vars(task).update(vars(base));task.max_steps=4
  for side in (0,1,0,1):
   helper.swing(task,side);helper.land(task,side)
   for _ in range(5):task.update_events()
   self.assertEqual(task.success.item(),task.step_count.item()==4)
  self.assertEqual(task.step_count.item(),4)
 def test_counter_and_clock_features_are_normalized_to_new_task(self):
  task=FourStepTask.__new__(FourStepTask);task.step_count=torch.tensor([1,2]);task.elapsed=lambda:torch.tensor([3.,6.])
  with patch('humanoid_two_step_task.TwoStepTask.observation_features',return_value=torch.zeros(2,29)):
   x=task.observation_features()
  torch.testing.assert_close(x[:,24],torch.tensor([.25,.5]));torch.testing.assert_close(x[:,18],torch.tensor([.5,1.]))
 def test_receiving_quality_needs_contact_load_and_low_slip(self):
  c=torch.ones(1,2,dtype=torch.bool);loads=torch.tensor([[60.,40.]]);speed=torch.zeros(1,2);side=torch.tensor([0]);safe=torch.tensor([True])
  high=receiving_progress_quality(c,loads,speed,side,100.,safe)
  self.assertAlmostEqual(high.item(),1.)
  self.assertEqual(receiving_progress_quality(~c,loads,speed,side,100.,safe).item(),0.)
  self.assertEqual(receiving_progress_quality(c,loads,speed,torch.tensor([-1]),100.,safe).item(),0.)
  self.assertLess(receiving_progress_quality(c,torch.tensor([[10.,90.]]),speed,side,100.,safe).item(),high.item())
  self.assertLess(receiving_progress_quality(c,loads,torch.full_like(speed,.1),side,100.,safe).item(),high.item())
 def test_actor_output_preserved_after_feature_rescaling(self):
  class Policy(torch.nn.Module):
   def __init__(self):
    super().__init__();self.actor=torch.nn.Sequential(torch.nn.Linear(67,8),torch.nn.ELU(),torch.nn.Linear(8,6),torch.nn.Tanh());self.critic=torch.nn.Linear(67,1);self.log_std=torch.nn.Parameter(torch.full((6,),-.8))
  old=Policy();new=Policy();critic=new.critic.weight.detach().clone();runner=SimpleNamespace(device='cpu',alg=SimpleNamespace(policy=new),current_learning_iteration=0)
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'model.pt';model='/tmp/fourstep_test.usda';(p.parent/'task_config.json').write_text(json.dumps({'g1_profile':'twostep','observation_space':67,'model_usd':model}));torch.save({'model_state_dict':old.state_dict()},p)
   initialize_four_step_actor(runner,p,model)
   x=torch.randn(4,67);mapped=x.clone();mapped[:,62]/=2;mapped[:,56]/=1.5
   torch.testing.assert_close(old.actor(x),new.actor(mapped));torch.testing.assert_close(new.critic.weight,critic);torch.testing.assert_close(new.log_std,old.log_std)
   self.assertEqual(runner.current_learning_iteration,0)
 def test_distinct_profile(self):self.assertEqual(resolve_g1_settings('fourstep','+X')[2],'g1_walk_v23_fourstep_plusx')

if __name__=='__main__':unittest.main()
