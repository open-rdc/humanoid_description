"""Forward torso bias must retain sole contact geometry and original axes."""
import sys,json,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_forward_lean import lean_rotation

class LeanTests(unittest.TestCase):
 def test_positive_pitch_tilts_torso_top_toward_plus_x(self):
  r=lean_rotation(2);self.assertGreater((r@np.array([0,0,1]))[0],0)
  np.testing.assert_allclose(r.T@r,np.eye(3),atol=1e-12)
  self.assertAlmostEqual(np.linalg.det(r),1)
 def test_zero_lean_is_identity(self):np.testing.assert_array_equal(lean_rotation(0),np.eye(3))
 def test_solved_model_poses_preserve_solestances_and_move_com_forward(self):
  poses=json.loads((Path(__file__).resolve().parents[1]/'logs/diagnostics/forward_lean/candidate_poses.json').read_text())
  self.assertEqual([p['pitch_deg'] for p in poses],[0,2,4])
  for pose,target in zip(poses,[0,.005,.01]):
   self.assertAlmostEqual(pose['com_forward_shift_m'],target,places=5)
   self.assertLess(pose['sole_center_error_m'],.0001);self.assertLess(max(pose['sole_orientation_error_deg']),.01)
   self.assertTrue(all(0<z<.002 for z in pose['sole_min_z_m']))

if __name__=='__main__':unittest.main()
