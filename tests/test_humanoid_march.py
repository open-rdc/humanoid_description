"""Marching should reward real alternating lift, not standing or hopping."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from humanoid_march_rewards import marching_terms
CFG = SimpleNamespace(gait_stance_fraction=0.6, march_clearance_m=0.025)


def terms(phase=0.8, contact=(False, True), heights=(0.025, 0), drift=0, foot_drift=0):
    return marching_terms(torch.tensor([phase]), torch.tensor([contact]),
        torch.tensor([heights], dtype=torch.float), torch.tensor([[drift, 0.]]),
        torch.full((1, 2, 2), float(foot_drift)), CFG)


class MarchingTests(unittest.TestCase):
    def test_real_lift_beats_standing_without_needing_forward_motion(self):
        moving = terms()[0]['alternating_lift'].item()
        standing = terms(contact=(True, True), heights=(0, 0))[0]['alternating_lift'].item()
        self.assertGreater(moving, standing)
        self.assertEqual(standing, 0)
        self.assertEqual(terms(heights=(0, 0))[0]['alternating_lift'].item(), 0)

    def test_hopping_and_wrong_foot_cannot_earn_lift_credit(self):
        r,p,_ = terms(contact=(False, False), heights=(0.025, 0.025))
        self.assertEqual(r['alternating_lift'].item(), 0)
        self.assertGreater(p['both_airborne'].item(), 0)
        self.assertEqual(terms(contact=(True, False), heights=(0, 0.025))[0]['alternating_lift'].item(), 0)

    def test_symmetry_and_landing_target(self):
        left=terms()[0]['alternating_lift']
        right=terms(phase=0.3, contact=(True, False), heights=(0, 0.025))[0]['alternating_lift']
        torch.testing.assert_close(left,right)
        self.assertLess(terms(phase=0.999)[2][0,0].item(),0.001)

    def test_drift_and_excessive_lift_are_penalized(self):
        still=terms()[1]
        drift=terms(drift=0.15, foot_drift=0.10)[1]
        self.assertGreater(drift['drift'].item(), still['drift'].item())
        self.assertGreater(drift['foot_horizontal_drift'].item(), still['foot_horizontal_drift'].item())
        self.assertGreater(terms(heights=(0.10,0))[1]['excessive_lift'].item(),0)


if __name__ == '__main__':
    unittest.main()
