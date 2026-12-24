"""Behavioral checks for gait rewards and stateful control without starting Isaac Sim."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from humanoid_walk_rewards import walking_terms, landing_terms, planar_heading

CFG = NS(target_forward_velocity=0.5, velocity_tracking_sigma=0.2,
         gait_stance_fraction=0.6, min_air_time_s=0.08, max_air_time_s=0.45)


def terms(speed=0.5, contact=(True, False), phase=0.25, velocity=None):
    return walking_terms(torch.tensor([speed]), torch.tensor([contact]),
                         torch.tensor([phase]),
                         torch.zeros(1, 2, 3) if velocity is None else velocity,
                         CFG)


def env_method(name):
    source = Path(__file__).resolve().parents[1] / "scripts/train_humanoid_6dof.py"
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Humanoid6DofEnv")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = {"torch": torch, "planar_heading": planar_heading}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    return namespace[name]


class WalkRewardTests(unittest.TestCase):
    def test_stationary_gait_does_not_earn_forward_or_step_rewards(self):
        r = terms(speed=0.0)
        for name in ("tracking", "progress", "phase_contact"):
            self.assertAlmostEqual(r[name].item(), 0.0, places=6)
        self.assertGreater(terms()["tracking"].item(), terms(speed=0.2)["tracking"].item())
        self.assertLess(terms(speed=-0.2)["progress"].item(), 0.0)

    def test_contact_pattern_swaps_between_legs(self):
        left = terms(contact=(True, False), phase=0.25)["phase_contact"]
        wrong = terms(contact=(False, True), phase=0.25)["phase_contact"]
        right = terms(contact=(False, True), phase=0.75)["phase_contact"]
        self.assertGreater(left.item(), wrong.item())
        torch.testing.assert_close(left, right)
        self.assertEqual(terms(contact=(False, False))["flight"].item(), 1.0)
        self.assertEqual(terms(contact=(True, True))["flight"].item(), 0.0)

    def test_slip_penalty_ignores_swing_motion(self):
        velocity = torch.tensor([[[0., 0., 0.], [2., 0., 0.]]])
        self.assertEqual(terms(velocity=velocity)["slip"].item(), 0.0)
        self.assertGreater(terms(contact=(False, True), velocity=velocity)["slip"].item(), 0.0)

    def test_touchdown_bookkeeping_rejects_repeated_and_simultaneous_landings(self):
        sensors = [NS(data=NS(force_matrix_w=torch.zeros(1, 1, 1, 3))) for _ in range(2)]
        e = NS(_foot_sensors=sensors, cfg=NS(foot_contact_force_threshold=1.0),
               _foot_contact=torch.zeros(1, 2, dtype=torch.bool),
               _foot_air_time=torch.tensor([[0.2, 0.2]]),
               _touchdown_air_time=torch.zeros(1, 2),
               _alternating_touchdown=torch.zeros(1, 2, dtype=torch.bool),
               _last_touchdown=torch.tensor([-1]), step_dt=1/60,
               robot=NS(data=NS(joint_vel=torch.zeros(1, 6))), _joint_ids=list(range(6)),
               _previous_joint_velocity=torch.zeros(1, 6), _joint_acceleration=torch.zeros(1, 6),
               _feet_ids=[0,1], _swing_foot_origin=torch.zeros(1,2,3),
               _swing_base_origin=torch.zeros(1,2,3), _swing_started=torch.ones(1,2,dtype=torch.bool),
               _foot_forward_advance=torch.zeros(1,2), _body_forward_advance=torch.zeros(1,2),
               _foot_advance_delta=torch.zeros(1,2), _landing_lead=torch.zeros(1,2),
               _episode_heading=torch.tensor([[1.,0.,0.]]), _previous_root_pos=torch.zeros(1,3),
               _forward_displacement=torch.zeros(1))
        e.robot.data.body_link_pos_w = torch.zeros(1,2,3)
        e.robot.data.root_pos_w = torch.zeros(1,3)
        update = env_method("_update_foot_state")
        sensors[0].data.force_matrix_w[..., 2] = 10
        update(e)
        self.assertTrue(e._alternating_touchdown[0, 0])
        self.assertAlmostEqual(e._touchdown_air_time[0, 0].item(), 0.2, places=6)
        sensors[0].data.force_matrix_w.zero_(); update(e)
        sensors[0].data.force_matrix_w[..., 2] = 10; update(e)
        self.assertFalse(e._alternating_touchdown.any())
        sensors[0].data.force_matrix_w.zero_(); update(e)
        sensors[1].data.force_matrix_w[..., 2] = 10; update(e)
        self.assertTrue(e._alternating_touchdown[0, 1])
        sensors[1].data.force_matrix_w.zero_(); update(e)
        for sensor in sensors:
            sensor.data.force_matrix_w[..., 2] = 10
        update(e)
        self.assertFalse(e._alternating_touchdown.any())

    def test_swing_geometry_measures_forward_placement_relative_to_liftoff(self):
        sensors=[NS(data=NS(force_matrix_w=torch.zeros(2,1,1,3))) for _ in range(2)]
        positions=torch.tensor([[[0.,.1,.03],[0.,-.1,.03]],
                                [[10.,.1,.03],[10.,-.1,.03]]])
        base=torch.tensor([[0.,0.,.33],[10.,0.,.33]])
        e=NS(_foot_sensors=sensors,cfg=NS(foot_contact_force_threshold=1.),
             _foot_contact=torch.ones(2,2,dtype=torch.bool),_foot_air_time=torch.zeros(2,2),
             _touchdown_air_time=torch.zeros(2,2),_alternating_touchdown=torch.zeros(2,2,dtype=torch.bool),
             _last_touchdown=torch.tensor([1,1]),step_dt=1/60,_feet_ids=[0,1],
             _swing_foot_origin=torch.zeros(2,2,3),_swing_base_origin=torch.zeros(2,2,3),
             _swing_started=torch.zeros(2,2,dtype=torch.bool),_foot_forward_advance=torch.zeros(2,2),
             _body_forward_advance=torch.zeros(2,2),_foot_advance_delta=torch.zeros(2,2),
             _landing_lead=torch.zeros(2,2),_episode_heading=torch.tensor([[1.,0.,0.],[1.,0.,0.]]),
             _previous_root_pos=base.clone(),_forward_displacement=torch.zeros(2),
             robot=NS(data=NS(body_link_pos_w=positions,root_pos_w=base,joint_vel=torch.zeros(2,6))),
             _joint_ids=list(range(6)),_previous_joint_velocity=torch.zeros(2,6),
             _joint_acceleration=torch.zeros(2,6))
        sensors[1].data.force_matrix_w[...,2]=10
        update=env_method("_update_foot_state")
        update(e)  # Left foot lifts; right remains in stance.
        for _ in range(5): update(e)
        e.robot.data.body_link_pos_w[:,0,0]+=0.08
        e.robot.data.root_pos_w[:,0]+=0.02
        sensors[0].data.force_matrix_w[...,2]=10
        update(e)
        torch.testing.assert_close(e._foot_forward_advance[:,0],torch.tensor([.08,.08]),atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(e._body_forward_advance[:,0],torch.tensor([.02,.02]),atol=1e-6,rtol=1e-5)
        self.assertTrue(e._alternating_touchdown[:,0].all())
        self.assertTrue((e._touchdown_air_time[:,0]>=.08).all())
        self.assertFalse(e._alternating_touchdown[:,1].any())

    def test_target_speed_limit_even_with_action_jump(self):
        e = NS(previous_actions=torch.zeros(1, 6), actions=torch.zeros(1, 6),
               previous_raw_actions=torch.zeros(1, 6), raw_actions=torch.zeros(1, 6),
               _action_scale=torch.ones(6)*0.4, _default_controlled_joint_pos=torch.zeros(1,6),
               _joint_targets=torch.zeros(1,6), cfg=NS(action_filter_alpha=0.35,
               max_target_speed=2.5, gait_period_s=0.8), step_dt=1/60,
               robot=NS(data=NS(soft_joint_pos_limits=torch.tensor([[[-1., 1.]]]*6).reshape(1,6,2),
                                joint_vel=torch.zeros(1,6))), _joint_ids=list(range(6)),
               _previous_joint_velocity=torch.zeros(1,6), _gait_phase=torch.zeros(1),
               _previous_root_pos=torch.zeros(1,3))
        e.robot.data.root_pos_w = torch.zeros(1,3)
        env_method("_pre_physics_step")(e, torch.ones(1,6)*10)
        self.assertLessEqual(e._joint_targets.abs().max().item(), 2.5/60+1e-6)
        self.assertLessEqual(e.actions.abs().max().item(), 0.35+1e-6)
        self.assertTrue(torch.isfinite(e._joint_targets).all())
        e.cfg.task_mode = "stand"
        phase_before = e._gait_phase.clone()
        env_method("_pre_physics_step")(e, torch.zeros(1,6))
        torch.testing.assert_close(e._gait_phase, phase_before)


class ForwardLandingTests(unittest.TestCase):
    def landing(self, advance=0.08, body=0.03, lead=0.04, air=0.2,
                contact=(True,True), alternating=(True,False), speed=0.2, delta=0.01):
        cfg = NS(min_air_time_s=0.08,max_air_time_s=0.45,min_step_advance_m=0.025,
                 target_step_advance_m=0.08,min_step_body_advance_m=0.01,min_landing_lead_m=0.015)
        return landing_terms(torch.tensor([contact]),torch.tensor([[air,0.]]),
                             torch.tensor([alternating]),torch.tensor([[advance,0.]]),
                             torch.tensor([[body,0.]]),torch.tensor([[lead,0.]]),
                             torch.tensor([[delta,0.]]),torch.tensor([[True,False]]),
                             torch.tensor([speed]),cfg)

    def test_forward_supported_step_is_rewarded(self):
        self.assertGreater(self.landing()["step"].item(),0)
        self.assertGreater(self.landing(advance=0.08)["step"].item(),
                           self.landing(advance=0.03)["step"].item())

    def test_lifting_in_place_backward_and_sideways_landings_are_not_rewarded(self):
        for options in ({"advance":0.0},{"advance":-0.08},{"advance":0.01},
                        {"body":0.0},{"body":-0.03},{"lead":-0.02},
                        {"alternating":(False,False)},{"contact":(True,False)},
                        {"air":0.01},{"air":0.6}):
            self.assertEqual(self.landing(**options)["step"].item(),0.0,options)
            self.assertEqual(self.landing(**options)["air_time"].item(),0.0,options)

    def test_swing_reward_is_signed_and_requires_body_motion(self):
        self.assertEqual(self.landing(speed=0.0)["swing"].item(),0.0)
        self.assertGreater(self.landing(delta=0.01)["swing"].item(),0.0)
        self.assertLess(self.landing(delta=-0.01)["swing"].item(),0.0)

    def test_heading_is_horizontal_and_handles_rotated_world_coordinates(self):
        q=torch.tensor([[1.,0.,0.,0.],[math.sqrt(.5),0.,0.,math.sqrt(.5)]])
        heading=planar_heading(q)
        torch.testing.assert_close(heading,torch.tensor([[1.,0.,0.],[0.,1.,0.]]),atol=1e-6,rtol=1e-6)
        self.assertAlmostEqual((torch.tensor([0.,.08,0.])*heading[1]).sum().item(),.08,places=6)


if __name__ == "__main__":
    unittest.main()
