"""Contact-point slip must distinguish sliding from rotation about contact."""
import unittest,sys
from pathlib import Path
import torch
from tensordict import TensorDict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_grip_task import contact_point_velocity,grip_penalties,mirror_grip_observations,grip_symmetry_augmentation,MATERIAL
from humanoid_g1_frames import resolve_g1_settings

class GripTests(unittest.TestCase):
 def test_rotation_about_stationary_contact_is_not_sliding(self):
  position=torch.zeros(1,2,3);linear=torch.tensor([[[1.,0,0],[.2,0,0]]]);angular=torch.tensor([[[0.,0,1.],[0,0,0.]]]);point=torch.tensor([[[0.,1,0],[0,0,0.]]])
  velocity,valid=contact_point_velocity(position,linear,angular,point)
  torch.testing.assert_close(velocity[0,0],torch.zeros(3));self.assertTrue(valid.all());self.assertAlmostEqual(velocity[0,1,0].item(),.2,places=6)
 def test_invalid_contact_point_falls_back_to_link_velocity(self):
  z=torch.zeros(1,2,3);linear=torch.ones_like(z)
  velocity,valid=contact_point_velocity(z,linear,z,torch.full_like(z,float('nan')))
  torch.testing.assert_close(velocity,linear);self.assertFalse(valid.any());self.assertTrue(torch.isfinite(velocity).all())
 def test_slide_penalty_requires_contact_and_increases_with_speed(self):
  contact=torch.tensor([[True,False]]);goal=torch.tensor([0]);knee=torch.tensor([[.04,.04]])
  low=grip_penalties(contact,torch.tensor([[[.02,0,0],[2.,0,0]]]),goal,knee)
  high=grip_penalties(contact,torch.tensor([[[.1,0,0],[2.,0,0]]]),goal,knee)
  self.assertLess(low['feet_slide'].item(),high['feet_slide'].item());self.assertGreater(high['fast_contact_slip'].item(),0)
  off=grip_penalties(torch.zeros_like(contact),torch.ones(1,2,3),goal,knee)
  self.assertTrue(all(v.item()==0 for v in off.values()))
 def test_knee_proximity_is_smooth_before_contact(self):
  contact=torch.zeros(1,2,dtype=torch.bool);velocity=torch.zeros(1,2,3);goal=torch.tensor([0]);values=[]
  for height in (.03,.02,.01,0.):values.append(grip_penalties(contact,velocity,goal,torch.tensor([[height,.04]]))['knee_proximity'].item())
  self.assertEqual(values[0],0);self.assertEqual(values[1],0);self.assertLess(values[1],values[2]);self.assertLess(values[2],values[3])
 def test_mirror_is_involution_and_swaps_goal_and_swing_features(self):
  x=torch.arange(46,dtype=torch.float32)[None].repeat(3,1)
  y=mirror_grip_observations(x);torch.testing.assert_close(mirror_grip_observations(y),x)
  for start in (36,38,40,42):torch.testing.assert_close(y[:,start:start+2],x[:,start:start+2].flip((-1,)))
  torch.testing.assert_close(y[:,44:],x[:,44:])
 def test_symmetry_supports_tensordict_and_action_only_calls(self):
  x=torch.randn(4,46);td=TensorDict({'policy':x},batch_size=[4]);a=torch.randn(4,6)
  obs,action=grip_symmetry_augmentation(td,a)
  self.assertEqual(obs.batch_size,torch.Size([8]));torch.testing.assert_close(obs['policy'][:4],x)
  self.assertEqual(action.shape,(8,6));torch.testing.assert_close(action[:4],a)
  none,action2=grip_symmetry_augmentation(actions=a);self.assertIsNone(none);torch.testing.assert_close(action2,action)
 def test_material_and_version_are_explicit(self):
  self.assertGreaterEqual(MATERIAL['static_friction'],MATERIAL['dynamic_friction']);self.assertGreater(MATERIAL['dynamic_friction'],.5)
  self.assertEqual(resolve_g1_settings('grip','+X')[2],'g1_walk_v12_grip_plusx')
  self.assertEqual(resolve_g1_settings('lift','+X')[2],'g1_walk_v11_lift_plusx')


 def test_only_sole_shapes_receive_new_material(self):
  from humanoid_grip_task import sole_material_properties
  before=torch.full((3,5,3),.5)
  after,indices=sole_material_properties(before,['body','RP_Calf_Foot','RP_Calf_Foot2','waist'],[1,2,1,1])
  self.assertEqual(indices,[1,2,3])
  torch.testing.assert_close(after[:,[0,4]],before[:,[0,4]])
  torch.testing.assert_close(after[:,indices],torch.tensor([1.,.8,0.]).expand(3,3,3))
  with self.assertRaises(ValueError):sole_material_properties(before,['body'],[4])
 def test_actor_initialization_preserves_critic_and_new_iteration_count(self):
  import tempfile,json
  from types import SimpleNamespace
  from humanoid_grip_task import initialize_grip_actor
  class Policy(torch.nn.Module):
   def __init__(self):
    super().__init__();self.actor=torch.nn.Linear(46,6);self.critic=torch.nn.Linear(46,1);self.log_std=torch.nn.Parameter(torch.zeros(6))
  source=Policy();target=Policy();old_critic=target.critic.weight.detach().clone()
  with torch.no_grad():source.actor.weight.fill_(.7)
  runner=SimpleNamespace(device='cpu',alg=SimpleNamespace(policy=target),current_learning_iteration=0)
  with tempfile.TemporaryDirectory() as tmp:
   checkpoint=Path(tmp)/'model.pt';model='/tmp/humanoid_test_approved_model.usda'
   meta={'g1_profile':'lift','observation_space':46,'model_usd':model}
   (Path(tmp)/'task_config.json').write_text(json.dumps(meta));torch.save({'model_state_dict':source.state_dict()},checkpoint)
   copied=initialize_grip_actor(runner,checkpoint,model)
   self.assertIn('actor.weight',copied);torch.testing.assert_close(target.actor.weight,source.actor.weight)
   torch.testing.assert_close(target.critic.weight,old_critic);self.assertEqual(runner.current_learning_iteration,0)
   with self.assertRaises(ValueError):initialize_grip_actor(runner,checkpoint,'/tmp/different_model.usda')

if __name__=='__main__':unittest.main()
