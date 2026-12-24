import unittest
import torch
from test_humanoid_g1_progress import case
from humanoid_g1_balance_rewards import g1_balance_terms,stable_transfer_step
from humanoid_g1_frames import resolve_g1_settings

class BalanceTests(unittest.TestCase):
    def reward(self,s): return g1_balance_terms(**s,normal_forces=s['contact'].float()*45)

    def test_extreme_lift_loses_reward_and_adds_cost(self):
        low=self.reward(case(lift=.02));high=self.reward(case(lift=.14))
        self.assertLess(high[0]['feet_clearance'].item(),low[0]['feet_clearance'].item()*.01)
        self.assertGreater(high[1]['excess_clearance'].item(),low[1]['excess_clearance'].item())

    def test_lateral_cost_does_not_pay_for_standing(self):
        s=case(speed=0,contact=(True,True),lift=0)
        r,p,_,_=self.reward(s)
        self.assertEqual(r['forward_progress'].item(),0)
        self.assertEqual(r['feet_clearance'].item(),0)
        s['velocity'][0,1]=.2
        self.assertGreater(self.reward(s)[1]['lateral_velocity'].item(),p['lateral_velocity'].item())

    def inputs(self):
        return torch.zeros(1,2),torch.zeros(1,2,dtype=torch.bool),torch.tensor([[True,False]]),torch.tensor([[True,True]]),torch.tensor([[40.,40.]]),torch.zeros(1,2,3),torch.tensor([True]),1/60

    def test_one_bonus_after_six_loaded_samples_and_no_repeats(self):
        age,pending,landing,c,f,v,safe,dt=self.inputs();bonuses=[]
        for i in range(12):
            age,pending,bonus=stable_transfer_step(age,pending,landing if i==0 else torch.zeros_like(landing),c,f,v,safe,dt)
            bonuses.append(bonus.item())
        self.assertEqual(bonuses[:5],[0]*5)
        self.assertEqual(bonuses[5],.25)
        self.assertEqual(sum(bonuses),.25)

    def test_unloaded_slipping_fallen_or_lost_contact_cancels(self):
        for mode in ('unloaded','slipping','fallen','air'):
            age,pending,landing,c,f,v,safe,dt=self.inputs()
            age,pending,_=stable_transfer_step(age,pending,landing,c,f,v,safe,dt)
            if mode=='unloaded': f[:]=0
            if mode=='slipping': v[:,:,0]=.2
            if mode=='fallen':safe[:]=False
            if mode=='air':c[:]=False
            age,pending,bonus=stable_transfer_step(age,pending,torch.zeros_like(landing),c,f,v,safe,dt)
            self.assertFalse(pending.any());self.assertEqual(age.sum().item(),0);self.assertEqual(bonus.item(),0)

    def test_no_landing_and_reset_cannot_earn_transfer(self):
        age,pending,landing,c,f,v,safe,dt=self.inputs()
        for _ in range(20):
            age,pending,bonus=stable_transfer_step(age,pending,torch.zeros_like(landing),c,f,v,safe,dt)
            self.assertEqual(bonus.item(),0)

    def test_profile_preserves_old_replay(self):
        self.assertEqual(resolve_g1_settings('balance','+X')[2],'g1_walk_v7_balance_plusx')
        self.assertEqual(resolve_g1_settings(None,None,{'g1_profile':'stride','physical_front_axis':'+X'},True)[0],'stride')
