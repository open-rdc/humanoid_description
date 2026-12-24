import unittest
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_support_gravity import double_support_torques

class ToyDouble:
 def __init__(self):
  self.base='/World/HumanoidRobot/waist_link';self.feet=['/World/HumanoidRobot/RP_Calf_Foot','/World/HumanoidRobot/RP_Calf_Foot2'];self.mass=2.
  self.bodies={self.base:{'mass':2.,'com':np.array([0,0,.5])},**{p:{'mass':0.,'com':np.zeros(3)} for p in self.feet}}
  self.joints=[{'name':f'hip_{i}','parent':self.base,'child':p,'axis':'X','frame0':np.eye(4)} for i,p in enumerate(self.feet)]
 def evaluate(self,angles):
  poses={p:np.eye(4) for p in [self.base]+self.feet}
  feet=[np.array([[-.01,y-.01,0],[.01,y-.01,0],[.01,y+.01,0],[-.01,y+.01,0]]) for y in (.1,-.1)]
  return poses,np.array([0,0,.5]),feet

class DoubleSupportTests(unittest.TestCase):
 def test_symmetric_vertical_load_has_zero_base_moment_and_correct_joint_signs(self):
  torque,residual=double_support_torques(ToyDouble(),['hip_0','hip_1'],np.zeros(2),np.eye(3))
  np.testing.assert_allclose(residual,[0,0,0],atol=1e-12)
  np.testing.assert_allclose(torque,[-.981,.981],atol=1e-12)
 def test_load_shift_moment_and_invalid_shares(self):
  _,residual=double_support_torques(ToyDouble(),['hip_0','hip_1'],np.zeros(2),np.eye(3),(.75,.25))
  np.testing.assert_allclose(residual,[.981,0,0],atol=1e-12)
  with self.assertRaises(ValueError):double_support_torques(ToyDouble(),['hip_0','hip_1'],np.zeros(2),np.eye(3),(.8,.8))

 def test_measured_contact_points_and_validation(self):
  torque,residual=double_support_torques(ToyDouble(),['hip_0','hip_1'],np.zeros(2),np.eye(3),contact_points=[[0,.1,0],[0,-.1,0]])
  np.testing.assert_allclose(torque,[-.981,.981],atol=1e-12)
  np.testing.assert_allclose(residual,[0,0,0],atol=1e-12)
  with self.assertRaises(ValueError):double_support_torques(ToyDouble(),['hip_0','hip_1'],np.zeros(2),np.eye(3),contact_points=[[0,float('nan'),0],[0,0,0]])
