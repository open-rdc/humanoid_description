import sys,unittest,json,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_pace_walk_task import pace_rates,damped_recenter_terms,loaded_bonus_adjustment,PaceWalkTask
from humanoid_sustain_curriculum import learn_sustain_curriculum
class PaceTests(unittest.TestCase):
 def test_speed_reward_peaks_at_target_and_does_not_reward_standing(self):
  v=torch.tensor([0.,.06,.12,.18,.24,-.1]);good=torch.ones(6,dtype=torch.bool);reward,cost=pace_rates(v,good,good)
  self.assertEqual(reward[0].item(),0);self.assertEqual(reward[-1].item(),0);self.assertEqual(reward.argmax().item(),2);self.assertAlmostEqual(reward[2].item(),4.);self.assertEqual(cost[2].item(),0);self.assertGreater(cost[4],cost[3])
 def test_no_positive_speed_reward_in_air_or_unsafe_posture(self):
  a=torch.tensor([.12]);yes=torch.tensor([True]);no=~yes
  self.assertEqual(pace_rates(a,no,yes)[0].item(),0);self.assertEqual(pace_rates(a,yes,no)[0].item(),0)
 def test_lateral_reference_brakes_before_crossing_line(self):
  offset=torch.full((3,),.05);vy=torch.tensor([-.04,0.,.04]);_,reference,yaw,_=damped_recenter_terms(offset,torch.zeros(3),vy)
  self.assertGreater(reference[0],0);self.assertLess(reference[1],0);self.assertLess(reference[2],reference[1]);self.assertTrue((torch.cos(yaw)>0).all());self.assertTrue((reference.abs()<=.025).all())
 def test_mirror_symmetry(self):
  y=torch.tensor([-.2,.04]);yaw=torch.tensor([.1,-.1]);v=torch.tensor([.03,-.04]);a,r,h,_=damped_recenter_terms(y,yaw,v);b,r2,h2,_=damped_recenter_terms(-y,-yaw,-v)
  for k in a:torch.testing.assert_close(a[k],b[k])
  torch.testing.assert_close(r,-r2);torch.testing.assert_close(h,-h2)
 def test_bonus_reduction_does_not_remove_alternating_step_reward(self):
  count=torch.tensor([1,2,5]);event=torch.tensor([True,True,False]);torch.testing.assert_close(loaded_bonus_adjustment(event,count),torch.tensor([-.5,-1.,0.]))
 def test_actual_reward_replaces_speed_once_and_keeps_event_discrete(self):
  for dt in (1/60,1/30):
   task=PaceWalkTask.__new__(PaceWalkTask);task.line_state=lambda:(torch.zeros(1),torch.zeros(1));task.state=lambda:(torch.tensor([[45.,45.]]),torch.zeros(1,2),torch.zeros(1,2));task.total_weight=90.;task.elapsed=lambda:torch.tensor([3.]);task.loaded_step_event=torch.tensor([True]);task.step_count=torch.tensor([2])
   data=SimpleNamespace(root_lin_vel_w=torch.tensor([[.12,0.,0.]]),body_com_lin_vel_w=torch.tensor([[[.12,0.,0.]]]))
   task.env=SimpleNamespace(robot=SimpleNamespace(data=data),_episode_heading=torch.tensor([[1.,0.,0.]]),_body_mass_weights=torch.ones(1,1,1),_physical_fall_mask=torch.tensor([False]),step_dt=dt,device='cpu',extras={'log':{}})
   common=[None,None,torch.tensor([[0.,0.,-1.]]),torch.tensor([.315])]
   with patch('humanoid_recenter_walk_task.RecenterWalkTask.reward',return_value=torch.tensor([2+3*dt])):result=task.reward(common,None)
   torch.testing.assert_close(result,torch.tensor([1+4*dt]))
 def test_curriculum_1500_updates(self):
  raw=SimpleNamespace(cfg=SimpleNamespace(episode_length_s=6.),step_dt=1/60);env=SimpleNamespace(unwrapped=raw,reset=lambda:None);runner=SimpleNamespace(current_learning_iteration=0);calls=[]
  def learn(num_learning_iterations,init_at_random_ep_len):
   calls.append((runner.current_learning_iteration,raw.cfg.episode_length_s));runner.current_learning_iteration+=num_learning_iterations-1
  runner.learn=learn
  with tempfile.TemporaryDirectory() as d:
   learn_sustain_curriculum(runner,env,d,dict(pace_walk=True,recenter_walk=True,robust_walk=True,track_line=True,straight_walk=True));m=json.loads((Path(d)/'task_config.json').read_text());self.assertEqual(m['task_version'],'g1_walk_v30_pace_plusx')
  self.assertEqual(calls,[(0,30.),(500,60.),(1000,120.)]);self.assertEqual(runner.current_learning_iteration,1499)
if __name__=='__main__':unittest.main()
