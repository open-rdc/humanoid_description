import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import unittest
import numpy as np
from humanoid_support_com import com_target_correction

class ComFeedbackTests(unittest.TestCase):
 def test_local_mapping_correction_opposes_error(self):
  j=np.array([[.03,0,0],[0,-.05,.01]]);error=np.array([.003,-.004])
  dq=com_target_correction(j,error,np.zeros(2),.5,0)
  self.assertLess(error@(j@dq),0)
 def test_velocity_damping_and_bounds(self):
  v=np.array([1.,-1.]);j=np.eye(2)*.05
  dq=com_target_correction(j,np.zeros(2),v,0,.1)
  self.assertLess(v@(j@dq),0);self.assertLessEqual(abs(dq).max(),np.deg2rad(6))
 def test_invalid_data_and_degenerate_mapping(self):
  self.assertTrue(np.isfinite(com_target_correction(np.zeros((2,6)),np.ones(2),np.ones(2),.2,.1)).all())
  with self.assertRaises(ValueError):com_target_correction(np.eye(2),[float('nan'),0],[0,0],.2,.1)
