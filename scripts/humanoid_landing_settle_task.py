"""Require a load-bearing, low-slip 200 ms landing before success."""
import math
import json
from pathlib import Path
import torch
from humanoid_grip_task import (LandingGripTask, MATERIAL, SETTINGS as GRIP_SETTINGS,
    WEIGHTS as GRIP_WEIGHTS, EVENT_WEIGHTS as GRIP_EVENTS, contact_point_velocity,
    mirror_grip_observations)
from humanoid_landing_lift_task import sole_heights
from humanoid_step_reference import mirror_action_tensor

SETTINGS={**GRIP_SETTINGS,'landing_hold_s':.2,'touchdown_bonus':.3,
    'settle_slip_max_m_s':.05,'settle_ang_speed_max_rad_s':1.,
    'settle_vertical_speed_max_m_s':.1,'settle_lateral_speed_max_m_s':.08,
    'settle_forward_speed_max_m_s':.35,'settle_min_foot_weight_fraction':.1,
    'hold_improvement_bonus':.5,'touchdown_tangent_speed_cost':.1}
WEIGHTS={**GRIP_WEIGHTS,'post_landing_angular':.3,'post_landing_vertical':4.,
    'post_landing_lateral':4.}
EVENT_WEIGHTS={**GRIP_EVENTS,'touchdown_bonus':.3,'hold_improvement_bonus':.5,'touchdown_tangent_speed_cost':.1}


def settled_landing_step(contact,goal,height,touchdown_air,advance,lead,safe,
                         stable,peak,pending,hold,success,dt):
    """Only a qualified new opposite landing starts a stabilization attempt.

    Motion/slip violations reset the consecutive hold timer. Contact loss or
    unsafe posture cancels the attempt; initial double support cannot succeed.
    """
    index=goal[:,None];own=contact.gather(1,index)[:,0];other=contact.gather(1,1-index)[:,0]
    h=height.gather(1,index)[:,0]
    peak=torch.where(~own,torch.maximum(peak,h),peak)
    touchdown=(touchdown_air.gather(1,index)[:,0]>=.05-1e-6)&own
    valid=touchdown&(peak>=.008)&(advance.gather(1,index)[:,0]>=.01)&(lead.gather(1,index)[:,0]>=.005)&other&safe&~success
    pending=(pending|valid)&own&other&safe&~success
    hold=torch.where(pending&stable,hold+dt,torch.zeros_like(hold))
    event=pending&(hold>=SETTINGS['landing_hold_s']-1e-6)&~success
    success=success|event
    peak=torch.where(own,torch.zeros_like(peak),peak)
    return peak,pending,hold,success,valid,event


def stable_landing_mask(contact,valid_point,normal_forces,slip,angular,velocity,total_weight):
    return (contact.all(1)&valid_point.all(1)&(normal_forces>=.1*total_weight).all(1)
        &(slip<=.05).all(1)&(angular.norm(dim=1)<=1.)
        &(velocity[:,2].abs()<=.1)&(velocity[:,1].abs()<=.08)
        &(velocity[:,0].abs()<=.35))


def mirror_settle_observations(obs):
    if obs.shape[-1]!=48:raise ValueError('Settle symmetry expects 48 observations')
    result=obs.clone();result[...,:46]=mirror_grip_observations(obs[...,:46])
    return result


def settle_symmetry_augmentation(obs=None,actions=None,env=None):
    if obs is not None:
        mirrored=mirror_settle_observations(obs) if isinstance(obs,torch.Tensor) else obs.apply(mirror_settle_observations)
        obs=torch.cat((obs,mirrored),0)
    if actions is not None:actions=torch.cat((actions,mirror_action_tensor(actions)),0)
    return obs,actions


def initialize_settle_actor(runner,checkpoint,model_usd):
    """Pad only the input layer with two zero columns; preserve existing actor."""
    checkpoint=Path(checkpoint).expanduser().resolve()
    metadata=json.loads((checkpoint.parent/'task_config.json').read_text())
    if metadata.get('g1_profile') not in ('grip','settle') or metadata.get('observation_space') not in (46,48):
        raise ValueError('Expected compatible grip/settle actor')
    if Path(metadata['model_usd']).resolve()!=Path(model_usd).resolve():raise ValueError('Actor model differs')
    saved=torch.load(str(checkpoint),map_location=runner.device,weights_only=False)['model_state_dict']
    current=runner.alg.policy.state_dict();copied=[]
    for name,value in saved.items():
        if not (name.startswith('actor.') or name in ('std','log_std')):continue
        if name=='actor.0.weight' and value.shape[1]==46 and current[name].shape[1]==48:
            padded=torch.zeros_like(current[name]);padded[:,:46]=value;value=padded
        if name not in current or current[name].shape!=value.shape:raise ValueError('Actor shape mismatch '+name)
        current[name]=value;copied.append(name)
    if not any(n.startswith('actor.') for n in copied):raise ValueError('Missing actor')
    runner.alg.policy.load_state_dict(current,strict=True)
    return copied


class LandingSettleTask(LandingGripTask):
    def __init__(self,env,path,usd_path):
        super().__init__(env,path,usd_path)
        self.best_hold=torch.zeros(env.num_envs,device=env.device)
        self.stable=torch.zeros(env.num_envs,device=env.device,dtype=torch.bool)

    def reset(self,env_ids,state_indices=None):
        super().reset(env_ids,state_indices)
        self.best_hold[env_ids]=0;self.stable[env_ids]=False

    def observation_features(self):
        return torch.cat((super().observation_features(),self.pending.float()[:,None],
                          (self.hold/.2).clamp(0,1)[:,None]),1)

    def landing_motion(self):
        from humanoid_g1_frames import forward_heading
        e=self.env;d=e.robot.data
        point=torch.stack([s.data.contact_pos_w[:,0,0,:] for s in e._foot_sensors],1)
        contact_velocity,valid=contact_point_velocity(d.body_link_pos_w[:,e._feet_ids],
            d.body_link_lin_vel_w[:,e._feet_ids],d.body_link_ang_vel_w[:,e._feet_ids],point)
        heading=forward_heading(d.root_quat_w,e.cfg.forward_axis_sign)
        lateral=torch.stack((-heading[:,1],heading[:,0],torch.zeros(e.num_envs,device=e.device)),1)
        velocity=torch.stack(((d.root_lin_vel_w*heading).sum(1),(d.root_lin_vel_w*lateral).sum(1),d.root_lin_vel_w[:,2]),1)
        return contact_velocity,valid,velocity

    def update_events(self):
        e=self.env;d=e.robot.data
        contact_velocity,valid,velocity=self.landing_motion()
        forces=torch.stack([s.data.force_matrix_w[:,0,0,2].clamp(min=0) for s in e._foot_sensors],1)
        self.stable=stable_landing_mask(e._foot_contact,valid,forces,contact_velocity[:,:,:2].norm(dim=-1),d.root_ang_vel_b,velocity,self.total_weight)
        safe=(-d.projected_gravity_b[:,2]>math.cos(math.radians(25))) & (d.root_pos_w[:,2]-e.scene.env_origins[:,2]>.26) & ~e._physical_fall_mask
        self.peak,self.pending,self.hold,self.success,self.valid,self.just_success=settled_landing_step(
            e._foot_contact,self.goal,sole_heights(e),e._touchdown_air_time,
            e._foot_forward_advance,e._landing_lead,safe,self.stable,
            self.peak,self.pending,self.hold,self.success,e.step_dt)

    def reward(self,common,normal_forces):
        e=self.env;new_touch=self.valid&~self.touch_paid
        result=super().reward(common,normal_forces)
        contact_velocity,_,velocity=self.landing_motion()
        angular=e.robot.data.root_ang_vel_b
        pending=self.pending.float()
        penalties={'post_landing_angular':.3*angular.square().sum(1)*pending,
                   'post_landing_vertical':4.*velocity[:,2].square()*pending,
                   'post_landing_lateral':4.*velocity[:,1].square()*pending}
        speed=contact_velocity[:,:,:2].norm(dim=-1).gather(1,self.goal[:,None])[:,0]
        touchdown_cost=.1*(speed/.1).square().clamp(max=4)*new_touch
        improvement=(self.hold-self.best_hold).clamp(min=0)/.2
        self.best_hold=torch.maximum(self.best_hold,self.hold)
        # Grip inherited touchdown=1; reduce to .3, retain full success only at 200ms.
        result-=sum(penalties.values())*e.step_dt+.7*new_touch.float()+touchdown_cost
        result+=.5*improvement
        for k,v in penalties.items():e.extras['log']['Penalty/'+k]=v.mean()
        e.extras['log']['Penalty/touchdown_tangent_speed']=touchdown_cost.mean()
        e.extras['log']['Landing/pending_fraction']=self.pending.float().mean()
        e.extras['log']['Landing/stable_fraction']=(self.pending&self.stable).float().mean()
        e.extras['log']['Landing/consecutive_hold_s']=self.hold.mean()
        e.extras['log']['Landing/hold_improvement']=improvement.mean()
        if hasattr(e,'_eval_snapshot'):
            e._eval_snapshot.update(landing_pending=self.pending.clone(),landing_stable=self.stable.clone(),landing_hold_s=self.hold.clone(),landing_point_speed_m_s=speed.clone())
        return result
