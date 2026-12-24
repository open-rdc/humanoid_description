import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_line_refine_task import LineRefineWalkTask, refinement_costs
from humanoid_pace_walk_task import damped_recenter_terms

class LineRefineTests(unittest.TestCase):
    def test_preserves_left_right_symmetry(self):
        y=torch.tensor([-.2,.1]);yaw=torch.tensor([.2,-.1]);vy=torch.tensor([.03,-.02])
        a=refinement_costs(y,yaw,vy);b=refinement_costs(-y,-yaw,-vy)
        for k in a:
            torch.testing.assert_close(a[k],b[k])
            self.assertTrue((a[k]>=0).all())
    def test_only_specified_costs_change(self):
        y=torch.tensor([0.,.2]);yaw=torch.tensor([0.,.1]);vy=torch.tensor([0.,.03])
        base,*_=damped_recenter_terms(y,yaw,vy);extra=refinement_costs(y,yaw,vy)
        for k,ratio in [('offset',.25),('lateral_velocity',.1),('heading',.1)]:
            torch.testing.assert_close(extra[k],base[k]*ratio)
            self.assertEqual(extra[k][0].item(),0.)
    def test_reward_applies_extra_cost_once_with_dt(self):
        task=LineRefineWalkTask.__new__(LineRefineWalkTask)
        y=torch.tensor([.2]);yaw=torch.tensor([.1]);vy=torch.tensor([.03])
        task.line_state=lambda:(y,yaw)
        task.env=SimpleNamespace(_episode_heading=torch.tensor([[1.,0.,0.]]),
            robot=SimpleNamespace(data=SimpleNamespace(body_com_lin_vel_w=torch.tensor([[[.12,.03,0.]]]))),
            _body_mass_weights=torch.ones(1,1,1),step_dt=1/60,extras={'log':{}})
        with patch('humanoid_pace_walk_task.PaceWalkTask.reward',return_value=torch.tensor([3.])):
            actual=task.reward(None,None)
        torch.testing.assert_close(actual,3.-sum(refinement_costs(y,yaw,vy).values())/60)

if __name__=='__main__':unittest.main()
