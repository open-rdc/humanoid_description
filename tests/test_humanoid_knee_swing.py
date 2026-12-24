"""Behavioral checks preventing crouching/jumping exploits in knee shaping."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from humanoid_walk_rewards import knee_swing_terms
CFG = SimpleNamespace(gait_stance_fraction=0.6, swing_knee_edge_rad=math.radians(10),
                      swing_knee_peak_rad=math.radians(45), swing_knee_sigma_rad=math.radians(15))


def reward(degrees=45, contact=(False, True), phase=0.8, speed=0.3):
    return knee_swing_terms(torch.deg2rad(torch.tensor([[degrees, degrees]], dtype=torch.float)),
                           torch.tensor([contact]), torch.tensor([phase]), torch.tensor([speed]), CFG)['reward'].item()


class KneeSwingTests(unittest.TestCase):
    def test_mid_swing_prefers_moderate_flexion_over_straight_or_fully_bent(self):
        self.assertGreater(reward(), reward(degrees=10))
        self.assertGreater(reward(), reward(degrees=90))
        self.assertAlmostEqual(reward(degrees=0), 0)

    def test_both_grounded_or_both_airborne_earn_nothing(self):
        self.assertEqual(reward(contact=(True, True)), 0)
        self.assertEqual(reward(contact=(False, False)), 0)

    def test_stationary_or_backward_leg_waving_earns_nothing(self):
        self.assertEqual(reward(speed=0), 0)
        self.assertEqual(reward(speed=-0.2), 0)

    def test_left_right_symmetry_and_extension_before_landing(self):
        self.assertAlmostEqual(reward(), reward(contact=(True, False), phase=0.3), places=5)
        self.assertGreater(reward(degrees=15, phase=0.99), reward(degrees=45, phase=0.99))
        self.assertEqual(reward(contact=(True, False), phase=0.8), 0)


if __name__ == '__main__':
    unittest.main()
