import sys,unittest
from pathlib import Path
from types import SimpleNamespace
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_robust_walk_task import apply_material_factors,yaw_perturbed_quaternion,perturb_grounded_reset
class RobustTests(unittest.TestCase):
 def test_material_scaling_preserves_restitution_and_nominal(self):
  class View:
   def __init__(self):self.value=torch.tensor([[[1.,.8,.1]],[[1.,.8,.1]],[[1.,.8,.1]]])
   def get_material_properties(self):return self.value.clone()
   def set_material_properties(self,value,ids):self.value[ids]=value[ids]
  view=View();report=apply_material_factors(SimpleNamespace(root_physx_view=view),torch.tensor([1.,.9,1.1]));self.assertTrue(report['verified_readback'])
  torch.testing.assert_close(view.value[:,0,:2],torch.tensor([[1.,.8],[.9,.72],[1.1,.88]]));torch.testing.assert_close(view.value[:,:,2],torch.full((3,1),.1))
  with self.assertRaises(ValueError):apply_material_factors(SimpleNamespace(root_physx_view=view),torch.tensor([1.,-1.,1.]))
 def test_yaw_preserves_quaternion_norm_and_vertical_projection(self):
  q=torch.randn(8,4);q=q/q.norm(dim=1,keepdim=True);new=yaw_perturbed_quaternion(q,torch.linspace(-1,1,8))
  torch.testing.assert_close(new.norm(dim=1),torch.ones(8))
  # Third row of the rotation matrix stays unchanged under a world-Z rotation.
  def row(q):
   w,x,y,z=q.unbind(-1);return torch.stack((2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),1)
  torch.testing.assert_close(row(new),row(q),atol=1e-6,rtol=1e-5)
 def test_reset_preserves_joint_positions_and_root_height(self):
  writes={};robot=SimpleNamespace(write_root_state_to_sim=lambda x,env_ids:writes.update(root=x),write_joint_state_to_sim=lambda q,v,env_ids:writes.update(q=q,v=v))
  roots=torch.zeros(2,13);roots[:,2]=.32;roots[:,3]=1.;q=torch.randn(2,6)
  task=SimpleNamespace(indices=torch.tensor([0,1]),tensors={'root_state':roots,'joint_pos':q,'joint_vel':torch.zeros(2,6)})
  env=SimpleNamespace(device='cpu',scene=SimpleNamespace(env_origins=torch.zeros(2,3)),robot=robot,_joint_ids=list(range(6)),_previous_joint_velocity=torch.zeros(2,6))
  perturb_grounded_reset(env,task,torch.arange(2),torch.tensor([-1.,1.]),torch.full((2,2),.01),torch.full((2,6),.02))
  torch.testing.assert_close(writes['root'][:,2],roots[:,2]);torch.testing.assert_close(writes['q'],q);torch.testing.assert_close(writes['root'][:,7:9],torch.full((2,2),.01));torch.testing.assert_close(writes['v'],torch.full((2,6),.02))

class RobustCurriculumTests(unittest.TestCase):
 def test_120s_curriculum_preserves_global_update_numbers(self):
  import tempfile,json
  from humanoid_sustain_curriculum import learn_sustain_curriculum
  raw=SimpleNamespace(cfg=SimpleNamespace(episode_length_s=6.),step_dt=1/60);env=SimpleNamespace(unwrapped=raw,reset=lambda:None);runner=SimpleNamespace(current_learning_iteration=0);calls=[]
  def learn(num_learning_iterations,init_at_random_ep_len):
   calls.append((runner.current_learning_iteration,raw.cfg.episode_length_s));runner.current_learning_iteration+=num_learning_iterations-1
  runner.learn=learn
  with tempfile.TemporaryDirectory() as d:
   learn_sustain_curriculum(runner,env,d,{'robust_walk':True,'track_line':True,'straight_walk':True});m=json.loads((Path(d)/'task_config.json').read_text());self.assertEqual(m['task_version'],'g1_walk_v28_robust_plusx');self.assertFalse(m['rewards_changed'])
  self.assertEqual(calls,[(0,60.),(500,90.),(1000,120.)]);self.assertEqual(runner.current_learning_iteration,1499)

if __name__=='__main__':unittest.main()
