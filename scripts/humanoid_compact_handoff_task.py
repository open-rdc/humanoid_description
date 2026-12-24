"""Short foot placement and forward COM catch-up before supported next lift."""
import math
import torch
from humanoid_handoff_task import (HandoffTask,initialize_handoff_actor,
    handoff_symmetry_augmentation,SETTINGS as BASE_SETTINGS,WEIGHTS as BASE_WEIGHTS,
    EVENT_WEIGHTS as BASE_EVENTS,MATERIAL)
from humanoid_landing_lift_task import lift_shaping_terms
from humanoid_grip_task import contact_point_velocity

SETTINGS={**BASE_SETTINGS,'foot_target_min_advance_m':.01,'foot_target_max_advance_m':.02,
    'com_heel_tolerance_m':.005,'capture_heel_tolerance_m':.01,
    'capture_front_tolerance_m':.02,'min_com_forward_velocity_m_s':-.02,
    'com_catchup_bonus':.75,'actor_initialization':'v17 hidden features; zero final mean head; std 0.5',
    'bounded_actor_mean':True,'initial_actor_head_scale':0.,
    'action_scale':(.25,)*6,'positive_progress_cap_m_s':.05,'control_scale_comparisons_adopted':False}
WEIGHTS={**BASE_WEIGHTS,'goal_forward_swing':0.}
EVENT_WEIGHTS={**BASE_EVENTS,'com_catchup_bonus':.75}


def compact_landing_target(capture,liftoff_center):
    return torch.maximum(liftoff_center+.01,torch.minimum(capture+.003,liftoff_center+.02))


def receiving_alignment(com_x,capture_x,heel_x,front_x,com_vx):
    """Sagittal catch-up gate, not a full 3D stability certificate."""
    return ((com_x>=heel_x-.005)&(com_x<=front_x+.02)
        &(capture_x>=heel_x-.01)&(capture_x<=front_x+.02)&(com_vx>=-.02))


def catchup_progress(com_x,origin_com,anchor_heel,active,best):
    needed=(anchor_heel+.005-origin_com).clamp(min=.01)
    progress=((com_x-origin_com)/needed).clamp(0,1)*active
    new_best=torch.maximum(best,progress)
    return new_best,new_best-best


def configure_compact_policy(runner):
    """Bound the Gaussian mean; physical action clipping stays unchanged."""
    actor=runner.alg.policy.actor
    if not isinstance(actor[-1],torch.nn.Tanh):actor.append(torch.nn.Tanh())


def initialize_compact_actor(runner,checkpoint,model_usd):
    copied=initialize_handoff_actor(runner,checkpoint,model_usd,head_scale=1.)
    configure_compact_policy(runner)
    policy=runner.alg.policy
    head=[m for m in policy.actor.modules() if isinstance(m,torch.nn.Linear)][-1]
    with torch.no_grad():
        head.weight.zero_()
        if head.bias is not None:head.bias.zero_()
        if hasattr(policy,'log_std'):policy.log_std.fill_(math.log(.5))
        elif hasattr(policy,'std'):policy.std.fill_(.5)
    return copied


class CompactHandoffTask(HandoffTask):
    def __init__(self,env,path,usd_path):
        super().__init__(env,path,usd_path)
        self.align_started=torch.zeros(env.num_envs,device=env.device,dtype=torch.bool)
        self.align_origin=torch.zeros(env.num_envs,device=env.device)
        self.align_heel=torch.zeros_like(self.align_origin)
        self.align_best=torch.zeros_like(self.align_origin)

    def reset(self,env_ids,state_indices=None):
        super().reset(env_ids,state_indices)
        self.align_started[env_ids]=False
        for name in ('align_origin','align_heel','align_best'):getattr(self,name)[env_ids]=0

    def geometry(self):
        com,centers,x,capture,target,front=super().geometry()
        e=self.env;goal=self.goal[:,None]
        current_link=(e.robot.data.body_link_pos_w[:,e._feet_ids]*e._episode_heading[:,None]).sum(2)
        origin_link=(e._swing_foot_origin*e._episode_heading[:,None]).sum(2)
        origin_center=(origin_link+x-current_link).gather(1,goal)[:,0]
        return com,centers,x,capture,compact_landing_target(capture,origin_center),front

    def receiving_state(self):
        from isaaclab.utils.math import quat_apply
        e=self.env;d=e.robot.data;heading=e._episode_heading
        side=torch.where(self.handoff_complete,self.stance_side,self.goal).clamp(min=0)[:,None]
        com=(d.body_com_pos_w*e._body_mass_weights).sum(1)
        velocity=(d.body_com_lin_vel_w*e._body_mass_weights).sum(1)
        com_x=(com*heading).sum(1);vx=(velocity*heading).sum(1)
        capture=com_x+vx*torch.sqrt((com[:,2]-e.scene.env_origins[:,2]).clamp(.15,.55)/9.81)
        local=e._g1_sole_support_vertices;n=local.shape[1]
        q=d.body_link_quat_w[:,e._feet_ids,None,:].expand(-1,-1,n,-1)
        points=d.body_link_pos_w[:,e._feet_ids,None,:]+quat_apply(q.reshape(-1,4),local[None].expand(e.num_envs,-1,-1,-1).reshape(-1,3)).reshape(e.num_envs,2,n,3)
        x=(points*heading[:,None,None]).sum(3)
        heel=x.amin(2).gather(1,side)[:,0];front=x.amax(2).gather(1,side)[:,0]
        return com_x,vx,capture,heel,front,side

    def receiving_alignment_ready(self):
        com_x,vx,capture,heel,front,_=self.receiving_state()
        return receiving_alignment(com_x,capture,heel,front,vx)

    def reward(self,common,normal_forces):
        e=self.env;d=e.robot.data;goal=self.goal.clone();index=goal[:,None];other=1-index
        com_x,vx,capture,heel,front,side=self.receiving_state()
        start=self.valid&~self.align_started
        self.align_origin[start]=com_x[start];self.align_heel[start]=heel[start];self.align_started|=start
        point=torch.stack([s.data.contact_pos_w[:,0,0,:] for s in e._foot_sensors],1)
        velocity,_=contact_point_velocity(d.body_link_pos_w[:,e._feet_ids],d.body_link_lin_vel_w[:,e._feet_ids],d.body_link_ang_vel_w[:,e._feet_ids],point)
        speed=velocity[:,:,:2].norm(dim=-1)
        safe=(-common[2][:,2]>math.cos(math.radians(25)))&(common[3]>.26)&~e._physical_fall_mask
        loaded=normal_forces.gather(1,side)[:,0]>=.4*self.total_weight
        aligned_motion=(self.align_started&e._foot_contact.all(1)&loaded&safe
            &(speed.gather(1,side)[:,0]<=.03)&(common[3]>=.28))
        self.align_best,delta=catchup_progress(com_x,self.align_origin,self.align_heel,aligned_motion,self.align_best)
        # Remove the inherited payment for moving the swing foot ever farther
        # ahead of the body. Existing placement reward now uses the 1-2 cm target.
        air=e._foot_air_time.gather(1,index)[:,0]
        old_rates,_,_,_=lift_shaping_terms(common[4],common[5],velocity,normal_forces,goal,safe,
            e._foot_forward_advance-e._body_forward_advance,air,self.credited_air,common[0],
            e._forward_displacement/e.step_dt,self.total_weight)
        support_speed=speed.gather(1,other)[:,0]
        contact=common[4].gather(1,other)[:,0]
        support_load=normal_forces.gather(1,other)[:,0]*contact
        support=(support_load/(.8*self.total_weight)).clamp(0,1)*(support_load>=.4*self.total_weight)*safe
        slide=(velocity*e._episode_heading[:,None]).sum(2).gather(1,other)[:,0]*contact
        useful=((e._forward_displacement/e.step_dt-slide.clamp(min=0))/.05).clamp(min=0)
        # Only remove the old extra credit beyond the commanded body speed.
        extra_progress=.8*(useful.clamp(max=2)-useful.clamp(max=1))*support*torch.exp(-(support_speed/.06).square())
        value=super().reward(common,normal_forces)
        value+=.75*delta-(old_rates['goal_forward_swing']/3+extra_progress)*e.step_dt
        e.extras['log']['Reward/goal_forward_swing']=value.new_zeros(())
        e.extras['log']['Reward/forward_progress']-=extra_progress.mean()
        e.extras['log'].update({'Compact/com_catchup_progress':delta.mean(),
            'Compact/action_clip_fraction':(e.raw_actions.abs()>=.999).float().mean(),
            'Compact/com_behind_heel_m':(heel-com_x).clamp(min=0).mean(),
            'Compact/capture_behind_heel_m':(heel-capture).clamp(min=0).mean(),
            'Compact/com_forward_velocity_m_s':vx.mean(),
            'Compact/receiving_aligned_fraction':receiving_alignment(com_x,capture,heel,front,vx).float().mean()})
        if hasattr(e,'_eval_snapshot'):
            e._eval_snapshot.update(compact_com_heel_margin_m=(com_x-heel).clone(),
                compact_capture_heel_margin_m=(capture-heel).clone(),compact_com_vx_m_s=vx.clone(),
                compact_com_catchup_progress=delta.clone())
        return value
