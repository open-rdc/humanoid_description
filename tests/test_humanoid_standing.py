import sys
from pathlib import Path
import unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_stand_rewards import standing_terms,summarize_evaluation,scale_standing_terms
from humanoid_mass_properties import uniform_mass_properties
from test_humanoid_walk import env_method
from types import SimpleNamespace as NS


class StandingRewardTests(unittest.TestCase):
    def state(self):
        return dict(gravity_b=torch.tensor([[0.,0.,-1.]]),linear_velocity_w=torch.zeros(1,3),
                    angular_velocity_b=torch.zeros(1,3),height=torch.tensor([.34]),
                    displacement_xy=torch.zeros(1,2),contact=torch.ones(1,2,dtype=torch.bool),
                    sole_velocity=torch.zeros(1,2,3),com_offset_xy=torch.zeros(1,2),
                    joint_velocity=torch.zeros(1,6),joint_acceleration=torch.zeros(1,6),
                    action_delta=torch.zeros(1,6),actions=torch.zeros(1,6),
                    terminated=torch.zeros(1,dtype=torch.bool),reference_height=.34)
    def score(self,**changes):
        state=self.state();state.update(changes);r,p=standing_terms(**state)
        return (sum(r.values())-sum(p.values())).item()
    def test_standing_scores_above_moving_slipping_lifting_or_crouching(self):
        stable=self.score()
        for changes in [dict(linear_velocity_w=torch.tensor([[.5,0.,0.]])),
                        dict(displacement_xy=torch.tensor([[.1,0.]])),
                        dict(contact=torch.tensor([[True,False]])),
                        dict(sole_velocity=torch.ones(1,2,3)),dict(height=torch.tensor([.25])),
                        dict(com_offset_xy=torch.tensor([[.05,0.]])),
                        dict(gravity_b=torch.tensor([[.5,0.,-.866]])),
                        dict(terminated=torch.tensor([True]))]:
            self.assertLess(self.score(**changes),stable)
        rewards,_=standing_terms(**self.state())
        self.assertFalse(any(key in rewards for key in ('forward_progress','forward_landing','feet_air_time','alternating_contact')))
    def test_time_integration_does_not_change_with_step_rate_and_terminal_is_once(self):
        totals=[]
        for hz in (60,120):
            total=0.0
            for step in range(hz):
                r,p=scale_standing_terms({'alive':torch.tensor([1.])},
                                        {'motion':torch.tensor([.2]),'termination':torch.tensor([float(step==hz-1)])},1/hz)
                total+=(sum(r.values())-sum(p.values())).item()
            totals.append(total)
        self.assertAlmostEqual(totals[0],-.2,places=5)
        self.assertAlmostEqual(totals[0],totals[1],places=5)

    def test_support_center_uses_contact_points_and_handles_airborne_nan(self):
        first=torch.tensor([[[[0.,1.,0.]]],[[[float('nan')]*3]]])
        second=torch.tensor([[[[2.,3.,0.]]],[[[float('nan')]*3]]])
        sensors=[NS(data=NS(contact_pos_w=first)),NS(data=NS(contact_pos_w=second))]
        e=NS(_foot_sensors=sensors,_foot_contact=torch.tensor([[True,True],[False,False]]),
             _feet_ids=[0,1],robot=NS(data=NS(body_link_pos_w=torch.tensor([[[9.,9.,9.],[9.,9.,9.]],
                                                                        [[4.,0.,0.],[6.,0.,0.]]]))))
        center=env_method('_standing_support_center')(e)
        torch.testing.assert_close(center,torch.tensor([[1.,2.,0.],[5.,0.,0.]]))
        self.assertTrue(torch.isfinite(center).all())

    def test_episode_statistics_distinguish_fall_timeout_and_unfinished_episode(self):
        sample=dict(height_m=.34,tilt_deg=0.,horizontal_speed_m_s=0.,drift_m=0.,
                    double_support=True,both_airborne=False,height_fail=False,tilt_fail=False,knee_fail=False,timeout=False)
        samples=[dict(sample) for _ in range(6)]
        samples[1]['height_fail']=True;samples[4]['timeout']=True
        s=summarize_evaluation(samples,.1)
        self.assertEqual(s['falls'],1);self.assertEqual(s['full_episode_timeouts'],1)
        np.testing.assert_allclose(s['completed_episode_durations_s'],[.2,.3])
        self.assertAlmostEqual(s['unfinished_episode_duration_s'],.1)
    def test_drift_reset_is_not_misreported_as_a_physical_fall(self):
        sample=dict(height_m=.3,tilt_deg=15.,horizontal_speed_m_s=.2,drift_m=.21,
                    double_support=True,both_airborne=False,height_fail=False,
                    tilt_fail=False,knee_fail=False,drift_fail=True,timeout=False)
        report=summarize_evaluation([sample],1/60)
        self.assertEqual(report['falls'],0)
        self.assertEqual(report['drift_only_resets'],1)
        self.assertEqual(report['failed_episodes'],1)



class MassPropertiesTests(unittest.TestCase):
    def test_closed_box_retains_mass_and_known_inertia(self):
        import trimesh
        mesh=trimesh.creation.box(extents=[2.,4.,6.]);mesh.apply_translation([1.,-2.,3.])
        p=uniform_mass_properties(mesh.vertices,mesh.faces,12.)
        np.testing.assert_allclose(p['center_of_mass'],[1.,-2.,3.],atol=1e-10)
        np.testing.assert_allclose(p['inertia_tensor'],np.diag([52.,40.,20.]),atol=1e-8)
        reconstructed=p['principal_axes']@np.diag(p['principal_inertia'])@p['principal_axes'].T
        np.testing.assert_allclose(reconstructed,p['inertia_tensor'],atol=1e-8)
        self.assertEqual(p['mass'],12.)
    def test_open_surface_requires_explicit_assumption_and_has_exact_lamina_inertia(self):
        vertices=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
        with self.assertRaises(ValueError):uniform_mass_properties(vertices,[[0,1,2]],3.)
        p=uniform_mass_properties(vertices,[[0,1,2]],3.,allow_surface=True)
        np.testing.assert_allclose(p['center_of_mass'],[1/3,1/3,0.],atol=1e-10)
        np.testing.assert_allclose(p['inertia_tensor'],[[1/6,1/12,0.],[1/12,1/6,0.],[0.,0.,1/3]],atol=1e-10)
        self.assertFalse(p['watertight']);self.assertIn('surface',p['assumption'])


if __name__=='__main__':unittest.main()
