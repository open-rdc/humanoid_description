"""Direction correction must affect observations and progress, never motor axes."""
from pathlib import Path
import ast,math,sys
from types import SimpleNamespace as NS
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_g1_frames import forward_heading,vectors_in_forward_frame,resolve_g1_settings
from humanoid_g1_progress_rewards import normalized_velocity_tracking


class G1FrameTests(unittest.TestCase):
    def test_plusx_motion_is_forward_and_minusx_motion_backward(self):
        q=torch.tensor([[1.,0.,0.,0.]])
        heading=forward_heading(q,1)
        movement=torch.tensor([[.2,0.,0.],[-.2,0.,0.]])
        progress=(movement*heading).sum(dim=1)
        self.assertGreater(progress[0].item(),0)
        self.assertLess(progress[1].item(),0)
        score=normalized_velocity_tracking(movement,.2)
        self.assertGreater(score[0].item(),score[1].item())

    def test_legacy_direction_and_yaw_rotation_are_preserved(self):
        q=torch.tensor([[math.cos(math.pi/4),0.,0.,math.sin(math.pi/4)]])
        torch.testing.assert_close(forward_heading(q,1),torch.tensor([[0.,1.,0.]]),atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(forward_heading(q,-1),torch.tensor([[0.,-1.,0.]]),atol=1e-6,rtol=1e-6)

    def test_horizontal_frame_conversion_does_not_mutate_state(self):
        value=torch.tensor([[.2,.1,.3]])
        torch.testing.assert_close(vectors_in_forward_frame(value,1),value)
        torch.testing.assert_close(vectors_in_forward_frame(value,-1),torch.tensor([[-.2,-.1,.3]]))
        torch.testing.assert_close(value,torch.tensor([[.2,.1,.3]]))

    def test_new_training_defaults_plusx_but_old_replay_uses_saved_minusx(self):
        self.assertEqual(resolve_g1_settings('progress',None),('progress','+X','g1_walk_v3_plusx'))
        self.assertEqual(resolve_g1_settings(None,None,{'g1_profile':'progress','physical_front_axis':'-X'},True),
                         ('progress','-X','g1_walk_v2'))
        self.assertEqual(resolve_g1_settings(None,None,{},True),('baseline','-X','g1_walk_v1'))
        with self.assertRaises(ValueError):resolve_g1_settings('progress','Y')

    def test_actual_g1_observation_keeps_plusx_speed_and_positive_command(self):
        source=Path(__file__).resolve().parents[1]/'scripts/train_humanoid_6dof.py'
        tree=ast.parse(source.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Humanoid6DofEnv')
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_get_observations')
        namespace={'torch':torch,'math':math}
        exec(compile(ast.Module(body=[method],type_ignores=[]),str(source),'exec'),namespace)
        data=NS(root_lin_vel_b=torch.tensor([[.2,0.,0.]]),root_ang_vel_b=torch.zeros(1,3),
                projected_gravity_b=torch.tensor([[0.,0.,-1.]]),joint_pos=torch.zeros(1,6),
                default_joint_pos=torch.zeros(1,6),joint_vel=torch.zeros(1,6))
        env=NS(robot=NS(data=data),_joint_ids=list(range(6)),num_envs=1,actions=torch.zeros(1,6),
               _gait_phase=torch.zeros(1),cfg=NS(task_mode='g1',forward_axis_sign=1.,target_forward_velocity=.2))
        obs=namespace['_get_observations'](env)['policy']
        self.assertEqual(tuple(obs.shape),(1,32))
        self.assertAlmostEqual(obs[0,0].item(),.2,places=6)
        self.assertAlmostEqual(obs[0,9].item(),.2,places=6)
        env.cfg.forward_axis_sign=-1
        self.assertAlmostEqual(namespace['_get_observations'](env)['policy'][0,0].item(),-.2,places=6)


if __name__=='__main__':unittest.main()
