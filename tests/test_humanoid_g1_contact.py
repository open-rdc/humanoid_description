import sys
from pathlib import Path
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_g1_contact_rewards import g1_contact_terms,loaded_support_quality
from humanoid_g1_frames import resolve_g1_settings
from test_humanoid_g1_progress import case


class ContactRewardTests(unittest.TestCase):
    def test_loaded_slip_reduces_positive_progress(self):
        state=case();normal=torch.tensor([[0.,90.]])
        grip=g1_contact_terms(**state,normal_forces=normal)
        state['sole_velocity'][0,1,0]=.1
        sliding=g1_contact_terms(**state,normal_forces=normal)
        self.assertLess(sliding[0]['forward_progress'].item(),grip[0]['forward_progress'].item())
        self.assertGreater(sliding[1]['feet_slide'].item(),grip[1]['feet_slide'].item())
        self.assertAlmostEqual(sliding[1]['feet_slide'].item(),.2,places=6)

    def test_fast_unloaded_swing_is_not_counted_as_support_slip(self):
        state=case();state['sole_velocity'][0,0,0]=2.
        _,p,_,metrics=g1_contact_terms(**state,normal_forces=torch.tensor([[0.,90.]]))
        self.assertEqual(p['feet_slide'].item(),0)
        self.assertEqual(metrics['support_quality'].item(),1)

    def test_sliding_cannot_hide_backward_penalty(self):
        state=case(speed=-.2);state['sole_velocity'][0,1,0]=.3
        r,_,_,_=g1_contact_terms(**state,normal_forces=torch.tensor([[0.,90.]]))
        self.assertAlmostEqual(r['forward_progress'].item(),-1.5,places=6)

    def test_no_load_or_tiny_force_cannot_earn_full_forward_credit(self):
        state=case(contact=(False,False))
        r,p,_,metrics=g1_contact_terms(**state,normal_forces=torch.zeros(1,2))
        self.assertEqual(metrics['support_quality'].item(),0)
        self.assertTrue(torch.isfinite(p['feet_slide']).all())
        state=case();r,_,_,_=g1_contact_terms(**state,normal_forces=torch.tensor([[0.,.1]]))
        self.assertLess(r['forward_progress'].item(),.1)

    def test_new_default_is_corrected_plusx_and_old_profiles_still_resolve(self):
        self.assertEqual(resolve_g1_settings(None,None),('contact','+X','g1_walk_v4_contact_plusx'))
        self.assertEqual(resolve_g1_settings(None,None,{'g1_profile':'progress','physical_front_axis':'+X'},True),('progress','+X','g1_walk_v3_plusx'))
        with self.assertRaises(ValueError):resolve_g1_settings('contact','-X')


if __name__=='__main__':unittest.main()
