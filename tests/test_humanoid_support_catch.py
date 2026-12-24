"""Stance load and capture-based placement must be bounded and non-exploitable."""
from pathlib import Path
import sys,unittest,json,tempfile
from types import SimpleNamespace
import torch
from tensordict import TensorDict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_support_catch_task import bounded_landing_target,placement_terms,mirror_catch_observations,catch_symmetry_augmentation,initialize_catch_actor
from humanoid_g1_frames import resolve_g1_settings

class CatchTests(unittest.TestCase):
 def terms(self,goal=.035,liftoff=0.,target=.04,contact=False,load=80.,speed=0.,budget=0.,safe=True):
  f=lambda x:torch.tensor([x],dtype=torch.float32)
  return placement_terms(f(goal),f(liftoff),f(target),f(.01),torch.tensor([contact]),f(load),f(speed),f(budget),torch.tensor([safe]),90.)
 def test_target_is_bounded_and_moves_ahead_with_com_velocity(self):
  com=torch.tensor([0.,0.,0.]);velocity=torch.tensor([-10.,.1,10.]);h=torch.tensor([.4]*3);support=torch.zeros(3)
  capture,target=bounded_landing_target(com,velocity,h,support)
  self.assertGreater(capture[2].item(),capture[1].item());self.assertTrue(((target>=.015)&(target<=.06)).all())
 def test_stationary_foot_or_contacting_foot_get_no_placement_credit(self):
  self.assertEqual(self.terms(goal=0.)[0].item(),0)
  self.assertEqual(self.terms(contact=True)[0].item(),0)
  self.assertEqual(self.terms(contact=True)[1].item(),0)
 def test_forward_placement_progress_requires_load_and_safety(self):
  self.assertGreater(self.terms()[0].item(),0)
  for kw in ({'load':0.},{'load':40.},{'safe':False},{'budget':.25}):self.assertEqual(self.terms(**kw)[0].item(),0)
  self.assertGreater(self.terms(load=20.)[2].item(),0)
 def test_stance_sliding_reduces_stability_credit(self):
  self.assertLess(self.terms(speed=.1)[1].item(),self.terms(speed=0.)[1].item())
 def test_backward_or_overshooting_placement_is_not_rewarded(self):
  self.assertEqual(self.terms(goal=-.02)[0].item(),0)
  self.assertLess(self.terms(goal=.12)[0].item(),self.terms()[0].item())
 def test_mirror_swaps_foot_x_and_reflects_foot_y(self):
  x=torch.randn(4,52);y=mirror_catch_observations(x)
  torch.testing.assert_close(mirror_catch_observations(y),x)
  torch.testing.assert_close(y[:,46:48],x[:,46:48].flip(-1));torch.testing.assert_close(y[:,48:50],-x[:,48:50].flip(-1));torch.testing.assert_close(y[:,50:],x[:,50:])
  td,_=catch_symmetry_augmentation(TensorDict({'policy':x},batch_size=[4]));self.assertEqual(td.batch_size,torch.Size([8]))
 def test_new_input_columns_preserve_old_actor_output(self):
  class Policy(torch.nn.Module):
   def __init__(self,n):
    super().__init__();self.actor=torch.nn.Sequential(torch.nn.Linear(n,6));self.critic=torch.nn.Linear(n,1);self.log_std=torch.nn.Parameter(torch.zeros(6))
  old=Policy(46);new=Policy(52);critic=new.critic.weight.detach().clone();runner=SimpleNamespace(device='cpu',alg=SimpleNamespace(policy=new),current_learning_iteration=0)
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'model.pt';model='/tmp/catch_model.usda';(Path(tmp)/'task_config.json').write_text(json.dumps({'g1_profile':'advance','observation_space':46,'model_usd':model}));torch.save({'model_state_dict':old.state_dict()},p)
   initialize_catch_actor(runner,p,model);x=torch.randn(4,46)
   torch.testing.assert_close(old.actor(x),new.actor(torch.cat((x,torch.randn(4,6)),1)));torch.testing.assert_close(new.critic.weight,critic)
   self.assertEqual(runner.current_learning_iteration,0)
 def test_profile_is_separate(self):self.assertEqual(resolve_g1_settings('catch','+X')[2],'g1_walk_v16_catch_plusx')

if __name__=='__main__':unittest.main()
