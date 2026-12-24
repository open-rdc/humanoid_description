import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_kinematics import HumanoidKinematics,axis_rotation
from humanoid_start_pose import grounded_pose_from_usd


class KinematicsTests(unittest.TestCase):
    def test_joint_motion_moves_child_about_correct_axis(self):
        model=HumanoidKinematics.__new__(HumanoidKinematics)
        model.body_root='waist'
        offset=np.eye(4);offset[:3,3]=[0.,0.,-.3]
        model.joints=[{'name':'hip','parent':'waist','child':'foot',
                       'frame0':np.eye(4),'inverse_frame1':offset,'axis':'Y'}]
        np.testing.assert_allclose(model.poses({})['foot'][:3,3],[0,0,-.3])
        np.testing.assert_allclose(model.poses({'hip':math.pi/2})['foot'][:3,3],[-.3,0,0],atol=1e-12)
        R=axis_rotation('Y',.7)[:3,:3]
        np.testing.assert_allclose(R.T@R,np.eye(3),atol=1e-12)

    def test_disconnected_graph_is_rejected(self):
        model=HumanoidKinematics.__new__(HumanoidKinematics);model.body_root='waist'
        model.joints=[{'name':'bad','parent':'missing','child':'foot'}]
        with self.assertRaises(ValueError):model.poses({})

    def test_nonzero_pose_uses_fk_for_ground_clearance(self):
        with patch('humanoid_kinematics.HumanoidKinematics') as mock:
            mock.return_value.evaluate.return_value=({},None,[np.array([[0.,0.,-.28]]),np.array([[0.,.1,-.30]])])
            angles={'hip':.5}
            height,quaternion=grounded_pose_from_usd('model.usd',joint_positions=angles)
            mock.return_value.evaluate.assert_called_once_with(angles)
            self.assertAlmostEqual(height,.301)
            self.assertEqual(quaternion,(1.,0.,0.,0.))


if __name__=='__main__':unittest.main()
