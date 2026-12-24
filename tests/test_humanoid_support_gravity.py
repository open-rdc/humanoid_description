import unittest
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_support_gravity import compensation_torques,potential_difference_torques
from humanoid_kinematics import axis_rotation

class ToySupport:
    def __init__(self):
        self.base='/World/HumanoidRobot/waist_link';self.foot='/World/HumanoidRobot/RP_Calf_Foot';self.mass=2.
        self.bodies={self.base:{'mass':2.,'com':np.array([.1,0,.5])},self.foot:{'mass':0.,'com':np.zeros(3)}}
        frame=np.eye(4)
        self.joints=[{'name':'hinge','parent':self.base,'child':self.foot,'axis':'Y','frame0':frame}]
    def poses(self,angles):
        foot=axis_rotation('Y',angles['hinge']);foot[:3,3]=foot[:3,:3]@np.array([0,0,-.4])
        return {self.base:np.eye(4),self.foot:foot}
    def evaluate(self,angles):return self.poses(angles),self.bodies[self.base]['com'],[]

class SupportGravityTests(unittest.TestCase):
    def test_known_gravity_moment_and_compensation_sign(self):
        k=ToySupport();q=np.zeros(1)
        torque=compensation_torques(k,['hinge'],q,0,np.eye(3))
        np.testing.assert_allclose(torque,[2*9.81*.1],atol=1e-9)
        np.testing.assert_allclose(torque,potential_difference_torques(k,['hinge'],q,0,np.eye(3)),atol=1e-6)
    def test_tilted_base_matches_independent_virtual_work(self):
        k=ToySupport();q=np.array([.2]);rotation=axis_rotation('Y',.3)[:3,:3]
        np.testing.assert_allclose(compensation_torques(k,['hinge'],q,0,rotation),
                                   potential_difference_torques(k,['hinge'],q,0,rotation),atol=1e-6)
