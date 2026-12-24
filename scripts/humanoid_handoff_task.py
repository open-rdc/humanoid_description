"""One forward landing, supported double-contact handoff, then next-foot lift.

This is a short curriculum task, not a continuous walking benchmark. Control,
model, v17 safety costs and original grounded reset states are unchanged.
"""
import math
import json
from pathlib import Path
import torch
from humanoid_load_transfer_task import (LoadTransferTask, transfer_event_step,
    mirror_transfer_observations, SETTINGS as BASE_SETTINGS,
    WEIGHTS as BASE_WEIGHTS, EVENT_WEIGHTS as BASE_EVENTS, MATERIAL)
from humanoid_grip_task import contact_point_velocity
from humanoid_landing_lift_task import sole_heights
from humanoid_step_reference import mirror_action_tensor

SETTINGS={**BASE_SETTINGS,'handoff_both_contact_hold_s':.10,
    'next_lift_supported_air_s':.05,'next_lift_min_clearance_m':.008,
    'handoff_min_waist_m':.28,'handoff_max_descent_m_s':.10,
    'handoff_progress_bonus':.5,'next_lift_progress_bonus':.5,
    'next_supported_lift_bonus':3.,'termination':'supported_next_lift_or_physical_failure_or_4s_timeout',
    'success_is_continuous_walk':False,'added_penalties':False,'initial_actor_head_scale':.3}
WEIGHTS={**BASE_WEIGHTS}
EVENT_WEIGHTS={**BASE_EVENTS,'handoff_progress_bonus':.5,
    'next_lift_progress_bonus':.5,'next_supported_lift_bonus':3.}


def handoff_progress(hold,ready,dt):
    """Proof requires consecutive load-bearing double-contact frames."""
    hold=torch.where(ready,hold+dt,torch.zeros_like(hold))
    return hold,hold>=.10-1e-6


def next_lift_progress(hold,ready,dt):
    hold=torch.where(ready,hold+dt,torch.zeros_like(hold))
    return hold,hold>=.05-1e-6


def mirror_handoff_observations(obs):
    if obs.shape[-1]!=56:raise ValueError('Handoff expects 56 observations')
    out=obs.clone();out[...,:54]=mirror_transfer_observations(obs[...,:54]);return out


def handoff_symmetry_augmentation(obs=None,actions=None,env=None):
    if obs is not None:
        mirrored=mirror_handoff_observations(obs) if isinstance(obs,torch.Tensor) else obs.apply(mirror_handoff_observations)
        obs=torch.cat((obs,mirrored),0)
    if actions is not None:actions=torch.cat((actions,mirror_action_tensor(actions)),0)
    return obs,actions


def initialize_handoff_actor(runner,checkpoint,model_usd,head_scale=SETTINGS['initial_actor_head_scale']):
    if not 0 < head_scale <= 1:raise ValueError('Actor head scale must be in (0,1]')
    checkpoint=Path(checkpoint).expanduser().resolve();meta=json.loads((checkpoint.parent/'task_config.json').read_text())
    if (meta.get('g1_profile'),meta.get('observation_space')) not in (('transfer',54),('handoff',56)):
        raise ValueError('Handoff source must be v17 transfer or handoff')
    if Path(meta['model_usd']).resolve()!=Path(model_usd).resolve():raise ValueError('Source model differs')
    saved=torch.load(str(checkpoint),map_location=runner.device,weights_only=False)['model_state_dict']
    current=runner.alg.policy.state_dict();copied=[]
    for name,value in saved.items():
        if not (name.startswith('actor.') or name in ('log_std','std')):continue
        if name=='actor.0.weight' and value.shape[1]==54 and current[name].shape[1]==56:
            padded=torch.zeros_like(current[name]);padded[:,:54]=value;value=padded
        if name not in current or current[name].shape!=value.shape:raise ValueError('Actor shape mismatch '+name)
        current[name]=value;copied.append(name)
    if not any(k.startswith('actor.') for k in copied):raise ValueError('No actor parameters')
    runner.alg.policy.load_state_dict(current,strict=True)
    head=[m for m in runner.alg.policy.actor.modules() if isinstance(m,torch.nn.Linear)][-1]
    with torch.no_grad():
        head.weight.mul_(head_scale)
        if head.bias is not None:head.bias.mul_(head_scale)
    return copied


class HandoffTask(LoadTransferTask):
    def __init__(self,env,path,usd_path):
        super().__init__(env,path,usd_path)
        self.next_air_hold=torch.zeros(env.num_envs,device=env.device)
        self.handoff_best=torch.zeros_like(self.next_air_hold)
        self.next_air_best=torch.zeros_like(self.next_air_hold)
        self.handoff_delta=torch.zeros_like(self.next_air_hold)
        self.next_air_delta=torch.zeros_like(self.next_air_hold)
        self.handoff_complete=torch.zeros(env.num_envs,device=env.device,dtype=torch.bool)
        self.next_lift_event=torch.zeros_like(self.handoff_complete)

    def reset(self,env_ids,state_indices=None):
        super().reset(env_ids,state_indices)
        for name in ('next_air_hold','handoff_best','next_air_best','handoff_delta','next_air_delta'):
            getattr(self,name)[env_ids]=0
        self.handoff_complete[env_ids]=False;self.next_lift_event[env_ids]=False

    def observation_features(self):
        base=super().observation_features()
        base[:,-1]=(self.hold/.10).clamp(0,1)
        return torch.cat((base,self.handoff_complete.float()[:,None],
            (self.next_air_hold/.05).clamp(0,1)[:,None]),1)

    def receiving_alignment_ready(self):
        return torch.ones_like(self.handoff_complete)

    def update_events(self):
        e=self.env;d=e.robot.data;goal=self.goal[:,None]
        point=torch.stack([s.data.contact_pos_w[:,0,0,:] for s in e._foot_sensors],1)
        velocity,_=contact_point_velocity(d.body_link_pos_w[:,e._feet_ids],d.body_link_lin_vel_w[:,e._feet_ids],d.body_link_ang_vel_w[:,e._feet_ids],point)
        speed=velocity[:,:,:2].norm(dim=-1)
        loads=torch.stack([s.data.force_matrix_w[:,0,0,2].clamp(min=0) for s in e._foot_sensors],1)*e._foot_contact
        height=d.root_pos_w[:,2]-e.scene.env_origins[:,2]
        safe=(-d.projected_gravity_b[:,2]>math.cos(math.radians(25)))&(height>.26)&~e._physical_fall_mask
        stable=safe&(height>=.28)&(d.root_lin_vel_w[:,2]>=-.10)
        before=~self.handoff_complete
        old_pending=self.pending.clone()
        (peak,pending,unused,valid,unused_event,ready,quality,phase,missing)=transfer_event_step(
            e._foot_contact,self.goal,sole_heights(e),e._touchdown_air_time,e._foot_forward_advance,e._landing_lead,safe,
            loads,speed,self.peak,self.pending,self.hold,self.total_weight,e.step_dt,self.contact_missing)
        alignment=self.receiving_alignment_ready()
        double_ready=phase&ready&e._foot_contact.all(1)&stable&before&alignment
        self.hold,event=handoff_progress(self.hold,double_ready,e.step_dt)
        event&=before
        self.peak=peak;self.pending=phase&~event&before;self.valid=valid&before
        self.load_ready=double_ready;self.transfer_phase=phase&before;self.contact_missing=missing
        self.transfer_quality=quality*before*e._foot_contact.all(1)*stable
        self.contact_lost=old_pending&~self.pending&~event&~e._foot_contact.gather(1,goal)[:,0]&safe
        self.step_completed.copy_(event);self.just_success.copy_(event)
        progress=(self.hold/.10).clamp(0,1)
        self.handoff_delta=(progress-self.handoff_best).clamp(min=0)
        self.handoff_best=torch.maximum(self.handoff_best,progress)
        # After confirmed handoff, goal flips only in reward(). Thus this uses
        # the receiving stance and opposite swing foot from the previous frame.
        stance=self.stance_side.clamp(min=0)[:,None]
        stance_load=loads.gather(1,stance)[:,0]
        stance_good=(e._foot_contact.gather(1,stance)[:,0]&(stance_load>=.55*self.total_weight)
            &(stance_load/loads.sum(1).clamp(min=1)>=.65)&(speed.gather(1,stance)[:,0]<=.06)&stable)
        h=sole_heights(e).gather(1,goal)[:,0]
        next_ready=(self.handoff_complete&(self.forward_steps>=1)&stance_good
            &~e._foot_contact.gather(1,goal)[:,0]&(h>=.008)&alignment)
        self.next_air_hold,self.next_lift_event=next_lift_progress(self.next_air_hold,next_ready,e.step_dt)
        progress=(self.next_air_hold/.05).clamp(0,1)
        self.next_air_delta=(progress-self.next_air_best).clamp(min=0)
        self.next_air_best=torch.maximum(self.next_air_best,progress)
        self.success.copy_(self.next_lift_event)

    def reward(self,common,normal_forces):
        event=self.step_completed.clone();old_phase=self.handoff_complete.clone()
        value=super().reward(common,normal_forces)
        # No second landing is requested here. Inherit v17 rates and costs;
        # add bounded, one-time progress toward support proof and next lift.
        self.handoff_complete|=event
        value+=.5*self.handoff_delta+.5*self.next_air_delta+3.*self.next_lift_event.float()
        e=self.env
        e.extras['log'].update({'Handoff/double_contact_progress':self.handoff_delta.mean(),
            'Handoff/confirmed_event':event.float().mean(),
            'Handoff/next_lift_progress':self.next_air_delta.mean(),
            'Handoff/supported_next_lift_event':self.next_lift_event.float().mean(),
            'Handoff/after_transfer_fraction':old_phase.float().mean()})
        if hasattr(e,'_eval_snapshot'):
            e._eval_snapshot.update(handoff_complete=self.handoff_complete.clone(),
                handoff_event=event,next_lift_supported_air_s=self.next_air_hold.clone(),
                supported_next_lift_event=self.next_lift_event.clone())
        return value
