"""Behavioral checks for the independent G1-reference walking objective."""
from pathlib import Path
import ast
import sys
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_g1_rewards import g1_walking_terms


def sample(speed=.3, contact=(False,True), clearance=.025):
    z=torch.zeros
    return dict(velocity=torch.tensor([[speed,0.,0.]]),angular_velocity=z(1,3),
        gravity=torch.tensor([[0.,0.,-1.]]),height=torch.tensor([.32]),
        contact=torch.tensor([contact]),sole_height=torch.tensor([[clearance,0.]]),
        sole_velocity=z(1,2,3),phase=torch.tensor([.75]),joint_pos=z(1,6),
        joint_vel=z(1,6),joint_acc=z(1,6),applied_torque=z(1,6),action_delta=z(1,6),
        soft_limits=torch.tensor([[[-.5,.5]]*6]),hip_roll_deviation=z(1,2),
        undesired_contacts=z(1),terminated=torch.tensor([False]),target_height=.32)


class G1RewardTests(unittest.TestCase):
    def test_command_tracking_prefers_forward_over_still_or_backward(self):
        def tracking(v):return g1_walking_terms(**sample(speed=v))[0]['track_lin_vel_xy'].item()
        self.assertGreater(tracking(.3),tracking(0))
        self.assertGreater(tracking(0),tracking(-.3))

    def test_alternating_contact_beats_standing_and_clearance_needs_support(self):
        moving=g1_walking_terms(**sample())[0]
        static=g1_walking_terms(**sample(contact=(True,True),clearance=0))[0]
        jumping=g1_walking_terms(**sample(contact=(False,False)))[0]
        self.assertGreater(moving['gait'].item(),static['gait'].item())
        self.assertGreater(moving['feet_clearance'].item(),static['feet_clearance'].item())
        self.assertEqual(jumping['feet_clearance'].item(),0)

    def test_limit_energy_and_action_costs_are_real_penalties(self):
        base=sample();_,baseline=g1_walking_terms(**base)
        base['joint_pos'][0,0]=.7;base['joint_vel'][0,0]=2
        base['applied_torque'][0,0]=-3;base['action_delta'][0,0]=1
        _,penalty=g1_walking_terms(**base)
        for name in ('dof_pos_limits','energy','action_rate','joint_vel'):
            self.assertGreater(penalty[name].item(),baseline[name].item())
        self.assertAlmostEqual(penalty['energy'].item(),2e-5*6,places=7)

    def test_nonfoot_contact_and_tilt_are_penalized(self):
        base=sample();base['undesired_contacts'][0]=2;base['gravity']=torch.tensor([[.5,0.,-.866]])
        _,p=g1_walking_terms(**base)
        self.assertEqual(p['undesired_contacts'].item(),2)
        self.assertGreater(p['flat_orientation'].item(),0)

    def test_new_reward_path_does_not_call_legacy_objectives(self):
        path=Path(__file__).resolve().parents[1]/'scripts/train_humanoid_6dof.py'
        tree=ast.parse(path.read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Humanoid6DofEnv')
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_get_g1_rewards')
        source=ast.unparse(method)
        for forbidden in ('standing_terms','marching_terms','landing_terms','knee_swing_terms'):
            self.assertNotIn(forbidden,source)
        self.assertIn('g1_walking_terms',source)


if __name__=='__main__':unittest.main()
