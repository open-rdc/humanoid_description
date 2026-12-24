"""Reward real torso advance over a low-slip support foot, not stepping alone."""
import math
import torch
from humanoid_grounded_walk_task import GroundedWalkTask, alternating_step_transition, SETTINGS as GROUNDED_SETTINGS, EVENT_WEIGHTS as GROUNDED_EVENTS
from humanoid_grip_task import WEIGHTS as GRIP_WEIGHTS, MATERIAL, contact_point_velocity, initialize_grip_actor
from humanoid_landing_lift_task import lift_shaping_terms
from humanoid_g1_progress_rewards import normalized_velocity_tracking

SETTINGS={**GROUNDED_SETTINGS,'target_forward_velocity':.05,'min_body_advance_m':.01,
    'target_body_advance_m':.02,'max_support_slip_per_step_m':.015,
    'slip_quality_scale_m':.025,'support_speed_quality_scale_m_s':.06,
    'min_supported_clear_air_s':.05,'in_place_step_bonus':.05,
    'touchdown_bonus':.05,'liftoff_bonus':.15}
SETTINGS['progress_scaled_step_bonuses']=SETTINGS.pop('step_bonuses')
WEIGHTS={**GRIP_WEIGHTS,'goal_lift':.5,'goal_forward_swing':.5,
         'track_lin_vel_xy':.2,'forward_progress':.8}
EVENT_WEIGHTS={k:v for k,v in GROUNDED_EVENTS.items() if not k.startswith('completed_step_')}
EVENT_WEIGHTS.update(in_place_step_bonus=.05,progress_scaled_step_first=1.,
    progress_scaled_step_second=2.,progress_scaled_step_later=3.,touchdown_bonus=.05,liftoff_bonus=.15)


def forward_step_quality(advance,support_slip,supported_air):
    positive=(advance/.02).clamp(0,1)*torch.exp(-(support_slip/.025).square())
    positive*=supported_air>=.05-1e-6
    negative=(-advance/.02).clamp(0,1)
    valid=(advance>=.01)&(support_slip<=.015)&(supported_air>=.05-1e-6)
    return positive-negative,valid


def body_progress_rates(body_speed,support_forward_speed,support_speed,other_load,
                        velocity,safe,total_weight):
    support=(other_load/(.8*total_weight)).clamp(0,1)*(other_load>=.4*total_weight)*safe
    slip_gate=torch.exp(-(support_speed/.06).square())
    # Subtract support-foot forward sliding; never reward a planted-feet retreat.
    useful=(body_speed-support_forward_speed.clamp(min=0)).clamp(min=0)
    forward=(useful/.05).clamp(max=2)*support*slip_gate
    backward=(-body_speed/.05).clamp(0,2)*safe
    return {'forward_progress':.8*(forward-backward),
            'track_lin_vel_xy':.2*normalized_velocity_tracking(velocity,.05,sigma=.05)*support*slip_gate}


def initialize_forward_actor(runner,checkpoint,model_usd):
    return initialize_grip_actor(runner,checkpoint,model_usd,allowed_profiles=('grounded','advance'))


class ForwardWalkTask(GroundedWalkTask):
    def __init__(self,env,path,usd_path):
        super().__init__(env,path,usd_path)
        self.step_origin=torch.zeros(env.num_envs,3,device=env.device)
        self.support_slip=torch.zeros(env.num_envs,device=env.device)
        self.supported_air=torch.zeros_like(self.support_slip)
        self.forward_steps=torch.zeros_like(self.completed_steps)

    def reset(self,env_ids,state_indices=None):
        super().reset(env_ids,state_indices)
        self.step_origin[env_ids]=self.env.robot.data.root_pos_w[env_ids]
        self.support_slip[env_ids]=0;self.supported_air[env_ids]=0;self.forward_steps[env_ids]=0

    def reward(self,common,normal_forces):
        e=self.env;data=e.robot.data;goal=self.goal.clone();event=self.step_completed.clone()
        index=goal[:,None];other=1-index
        velocity=common[0];gravity=common[2];height=common[3];contact=common[4];sole_height=common[5]
        safe=(-gravity[:,2]>math.cos(math.radians(25)))&(height>.26)&~e._physical_fall_mask
        point=torch.stack([s.data.contact_pos_w[:,0,0,:] for s in e._foot_sensors],1)
        feet_velocity,_=contact_point_velocity(data.body_link_pos_w[:,e._feet_ids],data.body_link_lin_vel_w[:,e._feet_ids],data.body_link_ang_vel_w[:,e._feet_ids],point)
        speed=feet_velocity[:,:,:2].norm(dim=-1)
        support_speed=speed.gather(1,other)[:,0];other_contact=contact.gather(1,other)[:,0]
        self.support_slip+=support_speed*other_contact*e.step_dt
        other_load=normal_forces.gather(1,other)[:,0]*other_contact
        qualified_air=(~contact.gather(1,index)[:,0])&other_contact&(other_load>=.4*self.total_weight)&safe&(sole_height.gather(1,index)[:,0]>=.008)
        self.supported_air+=qualified_air.float()*e.step_dt
        air=e._foot_air_time.gather(1,index)[:,0]
        old_rates,_,_,_=lift_shaping_terms(contact,sole_height,feet_velocity,normal_forces,goal,safe,
            e._foot_forward_advance-e._body_forward_advance,air,self.credited_air,
            velocity,e._forward_displacement/e.step_dt,self.total_weight)
        new_touch=self.valid&~self.touch_paid
        new_air=qualified_air&(air>=.05-1e-6)&~self.air_paid
        advance=((data.root_pos_w-self.step_origin)*e._episode_heading).sum(1)
        quality,valid_progress=forward_step_quality(advance,self.support_slip,self.supported_air)
        forward_event=event&valid_progress
        tiers=(self.forward_steps+1).clamp(max=3).float()
        new_bonus=(.05+tiers*quality)*event
        _,_,old_bonus=alternating_step_transition(goal,self.completed_steps,event)
        support_forward=(feet_velocity*e._episode_heading[:,None,:]).sum(2).gather(1,other)[:,0]*other_contact
        rates=body_progress_rates(e._forward_displacement/e.step_dt,support_forward,support_speed,other_load,velocity,safe,self.total_weight)
        value=super().reward(common,normal_forces)
        # Replace inherited v14 event and rate credits, keeping all safety costs.
        value+=new_bonus-old_bonus-.25*new_touch.float()-.25*new_air.float()
        value+=(sum(rates.values())-old_rates['forward_progress']-old_rates['track_lin_vel_xy']
                -(2/3)*(old_rates['goal_lift']+old_rates['goal_forward_swing']))*e.step_dt
        self.forward_steps+=forward_event.long()
        for k,v in rates.items():e.extras['log']['Reward/'+k]=v.mean()
        e.extras['log']['Reward/goal_lift']=(old_rates['goal_lift']/3).mean()
        e.extras['log']['Reward/goal_forward_swing']=(old_rates['goal_forward_swing']/3).mean()
        e.extras['log']['Walk/forward_step_event']=forward_event.float().mean()
        e.extras['log']['Walk/forward_steps_in_episode']=self.forward_steps.float().mean()
        e.extras['log']['Walk/body_advance_on_step_m']=(advance*event).sum()/event.sum().clamp(min=1)
        e.extras['log']['Walk/support_slip_on_step_m']=(self.support_slip*event).sum()/event.sum().clamp(min=1)
        e.extras['log']['Walk/forward_speed_m_s']=velocity[:,0].mean()
        if hasattr(e,'_eval_snapshot'):
            e._eval_snapshot.update(forward_completed_step_event=forward_event.clone(),
                forward_completed_steps=self.forward_steps.clone(),step_body_advance_m=advance.clone(),
                step_support_slip_m=self.support_slip.clone(),step_supported_air_s=self.supported_air.clone())
        ids=event.nonzero(as_tuple=False).flatten()
        if len(ids):
            self.step_origin[ids]=data.root_pos_w[ids]
            self.support_slip[ids]=0;self.supported_air[ids]=0
        return value
