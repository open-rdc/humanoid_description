"""v34: increase only v33's safe loaded forward speed reward by15%."""
from humanoid_line_refine_task import LineRefineWalkTask
from humanoid_pace_walk_task import pace_rates

SETTINGS={'speed_reward_multiplier':1.15,'effective_speed_reward_weight':4.6,
 'target_forward_m_s':.12,'width_m_s':.04,'other_rewards_changed':False,
 'motor_feedback_changed':False,'external_support':False}

def speed_refinement_rate(com_vx,safe,bearing):
    return (SETTINGS['speed_reward_multiplier']-1.)*pace_rates(com_vx,safe,bearing)[0]

class SpeedRefineWalkTask(LineRefineWalkTask):
    def reward(self,common,normal_forces):
        value=super().reward(common,normal_forces)
        e=self.env;d=e.robot.data
        com_velocity=(d.body_com_lin_vel_w*e._body_mass_weights).sum(1)
        com_vx=(com_velocity*e._episode_heading).sum(1)
        loads,_,_=self.state()
        safe=(-common[2][:,2]>.9063078)&(common[3]>.26)&~e._physical_fall_mask
        bearing=loads.sum(1)>=.7*self.total_weight
        extra=speed_refinement_rate(com_vx,safe,bearing)
        e.extras['log']['SpeedRefine/extra_speed_reward']=extra.mean()
        return value+extra*e.step_dt
