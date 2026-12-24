import math
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_motor_preview_controls import selected_joints, common_range, sweep_angle


class MotorPreviewTests(unittest.TestCase):
    def test_selection_only_contains_requested_group_and_side(self):
        self.assertEqual(selected_joints('hip_roll','left'),['left_hip_motor_joint2'])
        self.assertEqual(selected_joints('hip_pitch','right'),['right_leg_joint2'])
        self.assertEqual(selected_joints('knee','both'),['left_leg_joint18','right_leg_joint18'])
        with self.assertRaises(ValueError):selected_joints('other','left')

    def test_both_sides_use_intersection_of_limits(self):
        self.assertEqual(common_range({'left':(-50,50),'right':(-40,60)},['left','right']),(-40,50))
        with self.assertRaises(ValueError):common_range({'left':(0,10),'right':(20,30)},['left','right'])

    def test_sweep_never_exceeds_hip_or_confirmed_knee_limits(self):
        for lower,upper in ((-57.2958,57.2958),(0,70),(-20,40)):
            samples=[sweep_angle(lower,upper,i/100) for i in range(801)]
            self.assertAlmostEqual(samples[0],0)
            self.assertGreaterEqual(min(samples),lower)
            self.assertLessEqual(max(samples),upper)
            self.assertAlmostEqual(min(samples),lower,places=2)
            self.assertAlmostEqual(max(samples),upper,places=2)

    def test_knee_sweep_starts_at_zero_and_hits_70(self):
        self.assertAlmostEqual(sweep_angle(0,70,0),0)
        self.assertAlmostEqual(sweep_angle(0,70,4),70)
        self.assertAlmostEqual(sweep_angle(0,70,8),0)
        with self.assertRaises(ValueError):sweep_angle(70,0,0)


if __name__=='__main__':unittest.main()
