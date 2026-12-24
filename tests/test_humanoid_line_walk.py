import unittest,sys,json,tempfile,math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from tensordict import TensorDict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_line_walk_task import (line_geometry,line_costs,mirror_line_observations,line_symmetry_augmentation,initialize_line_actor,LineWalkTask)
from humanoid_sustain_curriculum import learn_sustain_curriculum
class LineWalkTests(unittest.TestCase):
 def test_heading_and_offset_use_start_frame(self):
  offset,yaw=line_geometry(torch.tensor([[2.,3.,.3]]),torch.tensor([[1.,1.,.3]]),torch.tensor([[1.,0.,0.]]),torch.tensor([[math.cos(.2),0.,0.,math.sin(.2)]]))
  torch.testing.assert_close(offset,torch.tensor([2.]));torch.testing.assert_close(yaw,torch.tensor([.4]))
 def test_slip_cost_requires_load_and_is_mirror_invariant(self):
  args=[torch.tensor([.1]),torch.tensor([.2]),torch.tensor([[20.,70.]]),torch.tensor([[.03,.06]]),90.]
  a=line_costs(*args);b=line_costs(-args[0],-args[1],args[2].flip(1),args[3].flip(1),90.)
  for k in a:torch.testing.assert_close(a[k],b[k])
  self.assertGreater(a['loaded_slip'].item(),0)
  self.assertEqual(line_costs(args[0],args[1],torch.zeros(1,2),args[3],90.)['loaded_slip'].item(),0)
 def test_mirror_roundtrip_and_extra_signs(self):
  x=torch.randn(5,72);y=mirror_line_observations(x);torch.testing.assert_close(mirror_line_observations(y),x)
  torch.testing.assert_close(y[:,69:71],-x[:,69:71]);torch.testing.assert_close(y[:,71],x[:,71])
  td,_=line_symmetry_augmentation(TensorDict({'policy':x},batch_size=[5]));self.assertEqual(td.batch_size,torch.Size([10]))
 def test_prefix_and_long_clock(self):
  t=LineWalkTask.__new__(LineWalkTask);t.line_state=lambda:(torch.tensor([0.,.3]),torch.tensor([0.,.5]))
  prefix=torch.randn(2,31);prefix[:,18]=torch.tensor([2.,10.]);expected=prefix.clone()
  with patch('humanoid_straight_walk_task.StraightWalkTask.observation_features',return_value=prefix):out=t.observation_features()
  torch.testing.assert_close(out[0,:31],expected[0]);self.assertAlmostEqual(out[1,18].item(),20/6,places=5)
  torch.testing.assert_close(out[:,31],torch.tensor([0.,1.]));self.assertEqual(out.shape,(2,34))
 def test_actor_output_and_noise_preserved_with_zero_new_weights(self):
  class Policy(torch.nn.Module):
   def __init__(self,n):
    super().__init__();self.actor=torch.nn.Sequential(torch.nn.Linear(n,8),torch.nn.ELU(),torch.nn.Linear(8,6),torch.nn.Tanh());self.critic=torch.nn.Linear(n,1);self.log_std=torch.nn.Parameter(torch.full((6,),-1.))
  old=Policy(69);new=Policy(72);critic=new.critic.weight.detach().clone();runner=SimpleNamespace(device='cpu',alg=SimpleNamespace(policy=new))
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'model.pt';model='/tmp/line_test.usda';(p.parent/'task_config.json').write_text(json.dumps({'g1_profile':'sustain','straight_walk':True,'observation_space':69,'model_usd':model}));torch.save({'model_state_dict':old.state_dict()},p)
   initialize_line_actor(runner,p,model)
  x=torch.randn(8,69);torch.testing.assert_close(old.actor(x),new.actor(torch.cat((x,torch.randn(8,3)),1)))
  torch.testing.assert_close(new.critic.weight,critic);torch.testing.assert_close(new.log_std,old.log_std)
 def test_v27_curriculum_has_1500_unique_updates(self):
  raw=SimpleNamespace(cfg=SimpleNamespace(episode_length_s=6.),step_dt=1/60);env=SimpleNamespace(unwrapped=raw,reset=lambda:None);runner=SimpleNamespace(current_learning_iteration=0);calls=[]
  def learn(num_learning_iterations,init_at_random_ep_len):
   calls.append((runner.current_learning_iteration,raw.cfg.episode_length_s));runner.current_learning_iteration+=num_learning_iterations-1
  runner.learn=learn
  with tempfile.TemporaryDirectory() as d:
   learn_sustain_curriculum(runner,env,d,{'track_line':True,'straight_walk':True});m=json.loads((Path(d)/'task_config.json').read_text());self.assertEqual(m['task_version'],'g1_walk_v27_line_plusx')
  self.assertEqual(calls,[(0,20.),(500,40.),(1000,60.)]);self.assertEqual(runner.current_learning_iteration,1499)
if __name__=='__main__':unittest.main()
