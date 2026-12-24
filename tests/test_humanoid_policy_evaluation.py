"""Evaluation must count pre-reset failures and only valid contact-point slip."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_policy_evaluation import summarize_walking_evaluation


def row(distance=.01,contact=(True,True)):
    r={'height_m':.3,'tilt_deg':5.,'horizontal_speed_m_s':.2,'drift_m':distance,
       'double_support':all(contact),'both_airborne':not any(contact),'timeout':False,
       'height_fail':False,'tilt_fail':False,'knee_fail':False,'drift_fail':False,
       'forward_distance_m':distance,'forward_delta_m':.01,'root_forward_velocity_m_s':.2,
       'clipped_action_fraction':0.,'torque_saturation_fraction':0.,
       'joint/knee/torque_nm':-2.,'valid_forward_landing_count':0.}
    for i,c in enumerate(contact):
        p=f'foot/{i}/'
        r.update({p+'contact':c,p+'contact_point_valid':True,p+'slip_m_s':0.,
                  p+'exact_sole_height_m':0.,p+'bbox_sole_height_m':0.,
                  p+'touchdown':False,p+'liftoff':False,p+'normal_force_n':40.})
    return r


class PolicyEvaluationTests(unittest.TestCase):
    def test_reset_durations_distance_and_reason_are_not_taken_after_reset(self):
        samples=[row(.01),row(.02),row(.01)]
        samples[1]['knee_fail']=True;samples[1]['height_m']=.24
        samples[1]['knee_force_n/cover']=2.
        samples[2]['timeout']=True
        summary=summarize_walking_evaluation(samples,1/60)
        self.assertEqual(summary['falls'],1)
        self.assertEqual(summary['full_episode_timeouts'],1)
        self.assertAlmostEqual(summary['episodes'][0]['duration_s'],2/60)
        self.assertEqual(summary['episodes'][0]['forward_distance_m'],.02)
        self.assertEqual(summary['episodes'][0]['knee_contact_bodies'],{'cover':2.})
        self.assertAlmostEqual(summary['total_forward_distance_m'],.03)

    def test_invalid_contact_points_and_airborne_motion_do_not_count_as_slip(self):
        samples=[row(),row(),row(contact=(False,True))]
        samples[0]['foot/0/slip_m_s']=.1
        samples[1]['foot/0/contact_point_valid']=False
        samples[1]['foot/0/slip_m_s']=100.
        samples[2]['foot/0/slip_m_s']=100.
        samples[2]['foot/0/exact_sole_height_m']=.015
        summary=summarize_walking_evaluation(samples,1/60)
        self.assertAlmostEqual(summary['mean_contact_slip_m_s'],.025)
        self.assertAlmostEqual(summary['contact_slip_over_0_02_fraction'],.25)
        self.assertAlmostEqual(summary['feet']['0']['valid_contact_point_fraction'],.5)
        self.assertAlmostEqual(summary['feet']['0']['max_swing_clearance_m'],.015)

    def test_no_contacts_returns_unknown_slip_instead_of_claiming_zero(self):
        summary=summarize_walking_evaluation([row(contact=(False,False))],1/60)
        self.assertIsNone(summary['mean_contact_slip_m_s'])
        self.assertEqual(summary['episodes'],[])

    def test_events_and_torque_peaks_are_counted_once(self):
        samples=[row(),row()]
        samples[0]['valid_forward_landing_count']=1.
        samples[1]['joint/knee/torque_nm']=-4.
        summary=summarize_walking_evaluation(samples,1/60)
        self.assertEqual(summary['valid_forward_landing_count'],1.)
        self.assertEqual(summary['joint_peak_torque_nm']['knee'],4.)


if __name__=='__main__':unittest.main()
