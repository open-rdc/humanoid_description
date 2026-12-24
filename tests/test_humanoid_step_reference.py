import unittest
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_step_reference import mirror_actions,reference_action

class StepReferenceTests(unittest.TestCase):
 def test_mirror_twice_restores_reference_and_preserves_bounds(self):
  a=np.array([[.2,-.5,.7,-.9,.3,.1]])
  np.testing.assert_array_equal(mirror_actions(mirror_actions(a)),a)
  self.assertLessEqual(abs(mirror_actions(a)).max(),1)
 def test_resampling_endpoints_and_bounded_amplitude(self):
  a=np.array([[0]*6,[1]*6],dtype=float)
  np.testing.assert_allclose(reference_action(a,1,2,.5),[.25]*6)
  np.testing.assert_allclose(reference_action(a,100,1,.75),[.75]*6)
 def test_invalid_reference_rejected(self):
  with self.assertRaises(ValueError):reference_action(np.zeros((0,6)),0)
  with self.assertRaises(ValueError):reference_action(np.zeros((2,6)),0,0)

 def test_observation_mirror_is_involution_and_has_correct_vector_parities(self):
  import torch
  from humanoid_step_reference import mirror_observations,mirror_action_tensor
  x=torch.arange(36,dtype=torch.float32).reshape(1,36)
  torch.testing.assert_close(mirror_observations(mirror_observations(x)),x)
  y=mirror_observations(x)
  self.assertEqual(y[0,1].item(),-1);self.assertEqual(y[0,3].item(),-3)
  self.assertEqual(y[0,4].item(),4);self.assertEqual(y[0,10].item(),-10)
  self.assertEqual(y[0,32].item(),33)
  a=torch.arange(6,dtype=torch.float32).reshape(1,6)
  torch.testing.assert_close(mirror_action_tensor(mirror_action_tensor(a)),a)
