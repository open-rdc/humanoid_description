"""Prevent stationary, hopping and contact-chatter exploits in progress walking."""
import sys
from pathlib import Path
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_g1_progress_rewards import g1_progress_terms, normalized_velocity_tracking


def case(speed=.2, contact=(False,True), lift=.005):
    z=torch.zeros
    return dict(velocity=torch.tensor([[speed,0.,0.]]),angular_velocity=z(1,3),
        gravity=torch.tensor([[0.,0.,-1.]]),height=torch.tensor([.32]),
        contact=torch.tensor([contact]),sole_height=torch.tensor([[lift,0.]]),
        sole_velocity=z(1,2,3),phase=torch.tensor([.75]),joint_pos=z(1,6),
        joint_vel=z(1,6),joint_acc=z(1,6),applied_torque=z(1,6),action_delta=z(1,6),
        soft_limits=torch.tensor([[[-.5,.5]]*6]),hip_roll_deviation=z(1,2),
        undesired_contacts=z(1),terminated=torch.tensor([False]),target_height=.32,
        measured_forward_speed=torch.tensor([speed]),alternating_touchdown=torch.tensor([[False,False]]),
        touchdown_air_time=z(1,2),foot_advance=z(1,2),body_advance=z(1,2),foot_lead=z(1,2))


class ProgressRewardTests(unittest.TestCase):
    def test_zero_tracking_at_standstill_and_negative_backward(self):
        v=torch.tensor([[0.,0.,0.],[.2,0.,0.],[-.2,0.,0.]])
        r=normalized_velocity_tracking(v,.2)
        self.assertAlmostEqual(r[0].item(),0,places=6)
        self.assertAlmostEqual(r[1].item(),1,places=6)
        self.assertLess(r[2].item(),0)

    def test_standing_gets_no_progress_gait_lift_or_touchdown_credit(self):
        r,p,e=g1_progress_terms(**case(speed=0,contact=(True,True),lift=0))
        self.assertAlmostEqual(r['track_lin_vel_xy'].item(),0,places=6)
        self.assertEqual(r['forward_progress'].item(),0)
        self.assertEqual(r['feet_clearance'].item(),0)
        self.assertNotIn('gait',r)
        self.assertEqual(e['alternating_forward_touchdown'].item(),0)

    def test_millimetre_lift_gets_gradual_credit_without_own_contact_gate(self):
        values=[]
        for height in (.001,.005,.01):
            r,_,_=g1_progress_terms(**case(contact=(True,True),lift=height))
            values.append(r['feet_clearance'].item())
        self.assertGreater(values[0],0)
        self.assertLess(values[0],values[1]);self.assertLess(values[1],values[2])

    def test_airborne_or_falling_motion_cannot_earn_forward_credit(self):
        airborne=case(contact=(False,False))
        r,_,_=g1_progress_terms(**airborne)
        self.assertEqual(r['forward_progress'].item(),0)
        self.assertEqual(r['track_lin_vel_xy'].item(),0)
        self.assertEqual(r['feet_clearance'].item(),0)
        falling=case();falling['gravity']=torch.tensor([[.8,0.,-.6]])
        r,_,_=g1_progress_terms(**falling)
        self.assertEqual(r['forward_progress'].item(),0)

    def test_backward_progress_penalty_and_roll_relaxation(self):
        r,p,_=g1_progress_terms(**case(speed=-.2))
        self.assertLess(r['forward_progress'].item(),0)
        state=case();state['hip_roll_deviation']=torch.tensor([[.1,-.1]])
        _,p,_=g1_progress_terms(**state)
        self.assertAlmostEqual(p['joint_deviation_legs'].item(),.04,places=6)

    def test_touchdown_requires_real_alternating_forward_step(self):
        state=case(contact=(True,True));state['alternating_touchdown'][0,0]=True
        state['touchdown_air_time'][0,0]=.1;state['foot_advance'][0,0]=.03
        state['body_advance'][0,0]=.01;state['foot_lead'][0,0]=.02
        _,_,event=g1_progress_terms(**state)
        self.assertAlmostEqual(event['alternating_forward_touchdown'].item(),.1,places=6)
        for field in ('touchdown_air_time','foot_advance','body_advance','foot_lead'):
            bad={k:v.clone() if isinstance(v,torch.Tensor) else v for k,v in state.items()}
            bad[field].zero_()
            self.assertEqual(g1_progress_terms(**bad)[2]['alternating_forward_touchdown'].item(),0)
        state['alternating_touchdown'].zero_()
        self.assertEqual(g1_progress_terms(**state)[2]['alternating_forward_touchdown'].item(),0)


if __name__=='__main__':unittest.main()
