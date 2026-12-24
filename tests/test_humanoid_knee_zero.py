"""Rebasing knee coordinates must preserve the physical motion at every angle."""
import math
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from build_humanoid_joint24_from_original import poses, origin, rebase_revolute_zero

SOURCE='''<robot name="test"><link name="hip"/><link name="calf"/><link name="foot"/>
<joint name="knee" type="revolute"><parent link="hip"/><child link="calf"/>
<origin xyz="0.03 0.02 -0.1" rpy="0.1 0.2 0.3"/><axis xyz="0 1 0"/>
<limit lower="-0.6" upper="0.9707963267948966" effort="7.5" velocity="33.51"/></joint>
<joint name="ankle" type="fixed"><parent link="calf"/><child link="foot"/>
<origin xyz="0 0 -0.2" rpy="0 0 0"/></joint></robot>'''


class KneeZeroTests(unittest.TestCase):
    def test_zero_45_and_90_are_same_physical_poses_as_before(self):
        old=ET.fromstring(SOURCE);new=ET.fromstring(SOURCE)
        rebase_revolute_zero(new,'knee',-0.6)
        for angle in (0,math.pi/4,math.pi/2):
            before=poses(old,{'knee':angle-0.6});after=poses(new,{'knee':angle})
            for name in before:np.testing.assert_allclose(before[name],after[name],atol=1e-12)

    def test_axis_pivot_and_motor_limits_are_unchanged(self):
        robot=ET.fromstring(SOURCE);j=robot.find("joint[@name='knee']")
        previous=origin(j);axis=np.array([0.,1.,0.])
        rebase_revolute_zero(robot,'knee',-0.6)
        current=origin(j)
        np.testing.assert_allclose(previous[:3,3],current[:3,3],atol=1e-12)
        np.testing.assert_allclose(previous[:3,:3]@axis,current[:3,:3]@axis,atol=1e-12)
        limit=j.find('limit')
        self.assertEqual(float(limit.get('lower')),0)
        self.assertAlmostEqual(float(limit.get('upper')),math.pi/2)
        self.assertEqual(limit.get('effort'),'7.5')
        self.assertEqual(limit.get('velocity'),'33.51')


if __name__=='__main__':unittest.main()
