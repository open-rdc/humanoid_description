import unittest
import torch
from test_humanoid_g1_progress import case
from humanoid_g1_stride_rewards import g1_stride_terms
from humanoid_g1_frames import resolve_g1_settings

class StrideTests(unittest.TestCase):
    def run_case(self,state):
        return g1_stride_terms(**state,normal_forces=state['contact'].float()*90)

    def test_lift_reduces_double_support_exploit_and_gets_dense_credit(self):
        ground=self.run_case(case(contact=(True,True),lift=0))[0]
        lift=self.run_case(case(lift=.01))[0]
        self.assertLess(ground['forward_progress'].item(),lift['forward_progress'].item())
        self.assertEqual(ground['feet_clearance'].item(),0)
        self.assertAlmostEqual(lift['feet_clearance'].item(),4.)

    def test_whole_body_translation_is_not_a_forward_swing(self):
        s=case(lift=.01);s['foot_advance'][0,0]=.03;s['body_advance'][0,0]=.03
        self.assertEqual(self.run_case(s)[0]['swing_forward'].item(),0)
        s['body_advance'][0,0]=.005
        self.assertAlmostEqual(self.run_case(s)[0]['swing_forward'].item(),2.)

    def test_dragging_grounded_foot_or_hopping_cannot_earn_swing_credit(self):
        for c in ((True,True),(False,False)):
            s=case(contact=c,lift=.02);s['foot_advance'][0,0]=.05
            r,_,_,_=self.run_case(s)
            self.assertEqual(r['swing_forward'].item(),0)

    def test_backward_cost_is_not_discounted_by_staying_grounded(self):
        r,_,_,_=self.run_case(case(speed=-.2,contact=(True,True),lift=0))
        self.assertAlmostEqual(r['forward_progress'].item(),-1.5)

    def test_valid_landing_reward_and_chatter_rejection(self):
        s=case(contact=(True,True),lift=0)
        s['alternating_touchdown'][0,0]=True
        s['touchdown_air_time'][0,0]=.1;s['foot_advance'][0,0]=.03
        s['body_advance'][0,0]=.01;s['foot_lead'][0,0]=.01
        self.assertAlmostEqual(self.run_case(s)[2]['alternating_forward_touchdown'].item(),.3,places=6)
        s['touchdown_air_time'][0,0]=.01
        self.assertEqual(self.run_case(s)[2]['alternating_forward_touchdown'].item(),0)

    def test_new_profile_and_legacy_replay(self):
        self.assertEqual(resolve_g1_settings('stride','+X')[2],'g1_walk_v5_stride_plusx')
        self.assertEqual(resolve_g1_settings(None,None,{'g1_profile':'contact','physical_front_axis':'+X'},True)[2],'g1_walk_v4_contact_plusx')
        with self.assertRaises(ValueError): resolve_g1_settings('stride','-X')
