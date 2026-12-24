import unittest
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from humanoid_support_attitude import attitude_target_correction

class AttitudeTests(unittest.TestCase):
 def test_correction_opposes_attitude_error_with_mixed_axis_signs(self):
  j=np.array([[-1.,0.,0.],[0.,1.,1.]])
  error=np.array([.02,-.03]);dq=attitude_target_correction(j,error,np.zeros(2),.5,0)
  self.assertLess(error@(j@dq),0)
 def test_rate_feedback_opposes_motion_and_is_bounded(self):
  j=np.eye(2);omega=np.array([10.,-10.]);dq=attitude_target_correction(j,np.zeros(2),omega,0,.1)
  self.assertLess(omega@dq,0);self.assertLessEqual(abs(dq).max(),np.deg2rad(3))
 def test_zero_gains_reproduce_baseline(self):
  np.testing.assert_array_equal(attitude_target_correction(np.eye(2),np.ones(2),np.ones(2),0,0),[0,0])
 def test_singular_mapping_remains_finite(self):
  self.assertTrue(np.isfinite(attitude_target_correction(np.zeros((2,6)),np.ones(2),np.ones(2),.5,.1)).all())
