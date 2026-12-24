import unittest
import torch
from test_humanoid_g1_progress import case
from humanoid_g1_exchange_rewards import g1_exchange_terms,support_history_step,qualified_landing_step
from humanoid_g1_frames import resolve_g1_settings

class ExchangeTests(unittest.TestCase):
    def reward(self,s,forces=None,average=None,elapsed=0):
        return g1_exchange_terms(**s,normal_forces=forces if forces is not None else s['contact'].float()*45,
             support_average=torch.tensor([[.5,.5]]) if average is None else average,
             support_elapsed=torch.tensor([elapsed]),foot_air_time=torch.zeros(1,2))

    def test_grounded_foot_gets_no_lift_credit(self):
        s=case(contact=(True,True),lift=.01)
        self.assertEqual(self.reward(s)[0]['feet_clearance'].item(),0)
        s['contact'][0,0]=False
        self.assertGreater(self.reward(s)[0]['feet_clearance'].item(),0)

    def test_balanced_standing_does_not_earn_unloading(self):
        r,_,_,_=self.reward(case(speed=0,contact=(True,True),lift=0))
        self.assertEqual(r['unloading'].item(),0)
        self.assertEqual(r['forward_progress'].item(),0)

    def test_unloading_is_symmetric_and_helps_before_liftoff(self):
        s=case(contact=(True,True),lift=0)
        left=self.reward(s,forces=torch.tensor([[5.,85.]]))[0]['unloading']
        s['phase']=(s['phase']+.5).remainder(1)
        right=self.reward(s,forces=torch.tensor([[85.,5.]]))[0]['unloading']
        self.assertGreater(left.item(),0);torch.testing.assert_close(left,right)

    def test_history_does_not_require_equal_load_every_instant(self):
        avg=torch.tensor([[.5,.5]]);t=torch.zeros(1)
        for i in range(240):
            forces=torch.tensor([[90.,0.]]) if (i//24)%2==0 else torch.tensor([[0.,90.]])
            avg,t=support_history_step(avg,t,forces,1/60)
        self.assertLess(abs(avg[0,0].item()-.5),.1)
        fixed=torch.tensor([[.5,.5]]);elapsed=torch.zeros(1)
        for _ in range(240):fixed,elapsed=support_history_step(fixed,elapsed,torch.tensor([[0.,90.]]),1/60)
        self.assertLess(fixed[0,0].item(),.05)
        p=self.reward(case(),average=fixed,elapsed=4)[1]['support_bias']
        self.assertGreater(p.item(),.5)

    def test_flight_does_not_skew_support_history(self):
        avg=torch.tensor([[.4,.6]]);t=torch.tensor([.5])
        actual,elapsed=support_history_step(avg,t,torch.zeros(1,2),1/60)
        torch.testing.assert_close(actual,avg);torch.testing.assert_close(elapsed,t)

    def test_chatter_cannot_unlock_same_side_repeat(self):
        last=torch.tensor([-1]);left=torch.tensor([[True,False]]);right=left.flip((1,))
        last,_,bonus=qualified_landing_step(last,left);self.assertAlmostEqual(bonus.item(),.1,places=6)
        last,_,_=qualified_landing_step(last,torch.zeros_like(left))
        last,valid,bonus=qualified_landing_step(last,left);self.assertFalse(valid.any());self.assertEqual(bonus.item(),0)
        last,valid,bonus=qualified_landing_step(last,right);self.assertTrue(valid[0,1]);self.assertAlmostEqual(bonus.item(),.6,places=6)

    def test_simultaneous_landings_and_profile(self):
        last,valid,bonus=qualified_landing_step(torch.tensor([-1]),torch.ones(1,2,dtype=torch.bool))
        self.assertEqual(last.item(),-1);self.assertFalse(valid.any());self.assertEqual(bonus.item(),0)
        self.assertEqual(resolve_g1_settings('exchange','+X')[2],'g1_walk_v8_exchange_plusx')
