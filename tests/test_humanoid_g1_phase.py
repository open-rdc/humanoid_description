import unittest
import torch
from test_humanoid_g1_progress import case
from humanoid_g1_phase_rewards import g1_phase_terms,contact_load_observations
from humanoid_g1_frames import resolve_g1_settings

class PhaseTests(unittest.TestCase):
    def reward(self,s):
        return g1_phase_terms(**s,normal_forces=s['contact'].float()*45,
                support_average=torch.tensor([[.5,.5]]),support_elapsed=torch.zeros(1),foot_air_time=torch.zeros(1,2))

    def test_standing_is_not_a_way_to_avoid_swing_cost(self):
        s=case(contact=(True,True),lift=0)
        grounded=self.reward(s)[1]['missed_swing']
        s['contact'][0,0]=False;s['sole_height'][0,0]=.01
        raised=self.reward(s)[1]['missed_swing']
        self.assertGreater(grounded.item(),0);self.assertEqual(raised.item(),0)

    def test_sides_obey_same_phase_shifted_cost(self):
        s=case(contact=(True,True),lift=0);left=self.reward(s)[1]['missed_swing']
        s['phase']=(s['phase']+.5).remainder(1)
        torch.testing.assert_close(left,self.reward(s)[1]['missed_swing'])

    def test_hopping_has_missing_support_cost(self):
        s=case(contact=(False,False),lift=.02)
        self.assertGreater(self.reward(s)[1]['missed_stance'].item(),0)

    def test_phase_boundaries_have_swing_grace(self):
        s=case(contact=(True,True),lift=0);s['phase'][:]=.56
        self.assertEqual(self.reward(s)[1]['missed_swing'].item(),0)

    def test_extra_observations_are_finite_bounded_and_contact_masked(self):
        actual=contact_load_observations(torch.tensor([[True,False]]),torch.tensor([[float('inf'),float('nan')]]))
        self.assertEqual(actual.shape,(1,4));self.assertTrue(torch.isfinite(actual).all())
        torch.testing.assert_close(actual,torch.tensor([[1.,0.,2.,0.]]))
        self.assertEqual(resolve_g1_settings('phase','+X')[2],'g1_walk_v9_phase_plusx')
