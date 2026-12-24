import math
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from humanoid_start_pose import pitch_contact_height


class StartPoseTests(unittest.TestCase):
    def test_feet_do_not_penetrate_for_neutral_or_small_lean(self):
        points = np.array([[-.05,-.10,-.3275],[.12,-.10,-.3275],
                           [-.05,.10,-.3275],[.12,.10,-.3275],[0.,0.,-.30]])
        for pitch in (0.,3.,-3.,5.):
            height, quat = pitch_contact_height(points,pitch)
            angle=math.radians(pitch)
            world_z=height-math.sin(angle)*points[:,0]+math.cos(angle)*points[:,2]
            self.assertAlmostEqual(world_z.min(),.001,places=9)
            self.assertTrue((world_z>=.001-1e-9).all())
            self.assertAlmostEqual(sum(q*q for q in quat),1.,places=9)
        self.assertAlmostEqual(pitch_contact_height(points,0.)[0],.3285,places=9)

    def test_invalid_geometry_fails_instead_of_guessing_height(self):
        for points in ([],[[0.,float('nan'),0.]],[[0.,0.]]):
            with self.assertRaises(ValueError):pitch_contact_height(points,0.)


if __name__=='__main__':unittest.main()
