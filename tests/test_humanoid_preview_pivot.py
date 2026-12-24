"""Relocating a preview hinge must preserve its chosen reference pose."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_kinematics import HumanoidKinematics, relocate_preview_pivot


def model():
    m=HumanoidKinematics.__new__(HumanoidKinematics)
    m.body_root='waist'
    calf=np.eye(4);calf[:3,3]=[0.03,0,-0.1]
    pin=np.eye(4);pin[:3,3]=[-0.04,0,-0.02]
    m.joints=[dict(name='hinge',parent='waist',child='calf',axis='Y',frame0=np.eye(4),inverse_frame1=calf),
              dict(name='pivot',parent='calf',child='pin',axis=None,frame0=pin,inverse_frame1=np.eye(4))]
    return m


class PivotTests(unittest.TestCase):
    def test_preserves_nonzero_reference_pose_and_axis(self):
        m=model();reference={'hinge':0.6};before=m.poses(reference)
        axis=m.joints[0]['frame0'][:3,1].copy()
        relocate_preview_pivot(m,'hinge','pivot',reference)
        after=m.poses(reference)
        for path in before:np.testing.assert_allclose(before[path],after[path],atol=1e-12)
        np.testing.assert_allclose(m.joints[0]['frame0'][:3,1],axis,atol=1e-12)

    def test_new_pivot_stays_fixed_while_calf_rotates(self):
        m=model();ref={'hinge':-0.4}
        position=relocate_preview_pivot(m,'hinge','pivot',ref)
        baseline=m.poses(ref)['calf']
        for angle in (-1.2,0,0.9):
            poses=m.poses({'hinge':angle})
            np.testing.assert_allclose(poses['pin'][:3,3],position,atol=1e-12)
            self.assertFalse(np.allclose(poses['calf'],baseline))


if __name__=='__main__':unittest.main()
