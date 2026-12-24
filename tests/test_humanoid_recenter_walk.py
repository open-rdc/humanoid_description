import sys,unittest,math,json,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_recenter_walk_task import recenter_terms,replaced_costs,RecenterWalkTask
from humanoid_straight_walk_task import directional_terms
from humanoid_line_walk_task import line_costs
from humanoid_sustain_curriculum import learn_sustain_curriculum
class RecenterTests(unittest.TestCase):
 def test_offset_cost_grows_past_old_saturation_and_has_gradient(self):
  y=torch.tensor([.6,1.8],requires_grad=True);costs,*_=recenter_terms(y,torch.zeros(2),torch.zeros(2));self.assertGreater(costs['offset'][1],costs['offset'][0]);costs['offset'].sum().backward();self.assertTrue((y.grad>0).all());torch.testing.assert_close(y.grad,torch.full((2,),8.))
 def test_reference_points_inward_and_heading_stays_forward(self):
  y=torch.tensor([-.5,0.,.5]);costs,vy,yaw,error=recenter_terms(y,torch.zeros(3),torch.zeros(3))
  torch.testing.assert_close(vy,torch.tensor([.03,0.,-.03]));self.assertTrue((torch.cos(yaw)>0).all());self.assertLessEqual(float(yaw.abs().max()),math.atan(.03/.12)+1e-6)
 def test_correct_return_is_preferred_to_outward_motion(self):
  y=torch.tensor([.2]);_,vy,yaw,_=recenter_terms(y,torch.zeros(1),torch.zeros(1));good,*_=recenter_terms(y,yaw,vy);bad,*_=recenter_terms(y,yaw,-vy)
  self.assertEqual(good['lateral_velocity'].item(),0);self.assertLess(sum(good.values()),sum(bad.values()))
 def test_mirror_and_zero_cost_on_line(self):
  y=torch.tensor([0.,.2]);yaw=torch.tensor([0.,.1]);v=torch.tensor([0.,-.02]);a,ref,ang,_=recenter_terms(y,yaw,v);b,ref2,ang2,_=recenter_terms(-y,-yaw,-v)
  for k in a:torch.testing.assert_close(a[k],b[k]);self.assertEqual(a[k][0].item(),0)
  torch.testing.assert_close(ref,-ref2);torch.testing.assert_close(ang,-ang2)
 def test_replacement_matches_existing_costs_without_removing_slip(self):
  y=torch.tensor([.1,.7,-1.8]);yaw=torch.tensor([.1,-.4,.7]);v=torch.tensor([.02,-.06,.1]);d=directional_terms(torch.full((3,),.12),v,y,torch.cos(yaw),torch.ones(3,dtype=torch.bool),torch.ones(3,dtype=torch.bool),torch.full((3,),3.));c=line_costs(y,yaw,torch.ones(3,2)*45,torch.ones(3,2)*.05,90.)
  torch.testing.assert_close(replaced_costs(y,yaw,v),-d['lateral_velocity']-d['lateral_offset']+c['offset']+c['heading']);self.assertTrue((c['loaded_slip']>0).all())
 def test_observation_preserves_near_line_and_extends_far_offset(self):
  task=RecenterWalkTask.__new__(RecenterWalkTask);task.line_state=lambda:(torch.tensor([.15,1.8]),torch.zeros(2));prefix=torch.randn(2,34);prefix[:,-3]=torch.tensor([.5,3.]);original=prefix.clone()
  with patch('humanoid_robust_walk_task.RobustLineWalkTask.observation_features',return_value=prefix):out=task.observation_features()
  torch.testing.assert_close(out[0],original[0]);self.assertAlmostEqual(out[1,-3].item(),6.,places=5);torch.testing.assert_close(out[1,:-3],original[1,:-3])
 def test_curriculum_1500_new_updates(self):
  raw=SimpleNamespace(cfg=SimpleNamespace(episode_length_s=6.),step_dt=1/60);env=SimpleNamespace(unwrapped=raw,reset=lambda:None);runner=SimpleNamespace(current_learning_iteration=0);calls=[]
  def learn(num_learning_iterations,init_at_random_ep_len):
   calls.append((runner.current_learning_iteration,raw.cfg.episode_length_s));runner.current_learning_iteration+=num_learning_iterations-1
  runner.learn=learn
  with tempfile.TemporaryDirectory() as d:
   learn_sustain_curriculum(runner,env,d,{'recenter_walk':True,'robust_walk':True,'track_line':True,'straight_walk':True});m=json.loads((Path(d)/'task_config.json').read_text());self.assertEqual(m['task_version'],'g1_walk_v29_recenter_plusx');self.assertTrue(m['rewards_changed'])
  self.assertEqual(calls,[(0,30.),(500,60.),(1000,120.)]);self.assertEqual(runner.current_learning_iteration,1499)
if __name__=='__main__':unittest.main()
