"""Confirm receiving-foot load before switching the next swing goal."""
import json,math
from pathlib import Path
import torch
from humanoid_support_catch_task import SupportCatchTask,mirror_catch_observations,SETTINGS as CATCH_SETTINGS,WEIGHTS as CATCH_WEIGHTS,EVENT_WEIGHTS as CATCH_EVENTS,MATERIAL
from humanoid_grip_task import contact_point_velocity
from humanoid_landing_lift_task import sole_heights
from humanoid_step_reference import mirror_action_tensor

SETTINGS={**CATCH_SETTINGS,'receiving_load_share_min':.65,'receiving_body_weight_min':.55,
    'receiving_slip_max_m_s':.06,'transfer_hold_s':.05,'contact_grace_s':.05,
    'transfer_improvement_bonus':.5,'lost_receiving_contact_cost':.25,
    'retention_interval_s':.15,'retention_hold_s':.10,'retention_bonus':.2,
    'retention_loss_cost':.5,'phase_sync_on_transfer':True}
WEIGHTS={**CATCH_WEIGHTS,'transfer_slip':.3,'transfer_pitch_rate':.2,'transfer_roll_rate':.1}
EVENT_WEIGHTS={**CATCH_EVENTS,'transfer_improvement_bonus':.5,'lost_receiving_contact_cost':.25,'retention_bonus':.2,'retention_loss_cost':.5}


def transfer_event_step(contact,goal,height,touchdown_air,advance,lead,safe,
                        loads,speed,peak,pending,hold,total_weight,dt,missing_time=None):
    index=goal[:,None];own=contact.gather(1,index)[:,0];other=contact.gather(1,1-index)[:,0]
    peak=torch.where(~own,torch.maximum(peak,height.gather(1,index)[:,0]),peak)
    valid=(touchdown_air.gather(1,index)[:,0]>=.05-1e-6)&own&other&safe&(peak>=.008)&(advance.gather(1,index)[:,0]>=.01)&(lead.gather(1,index)[:,0]>=.005)
    if missing_time is None:missing_time=torch.zeros_like(hold)
    candidate=pending|valid
    missing_time=torch.where(candidate&~own,missing_time+dt,torch.zeros_like(hold))
    active=candidate&safe&(own|(missing_time<=.05+1e-6))
    force=loads.clamp(min=0)*contact
    own_load=force.gather(1,index)[:,0];share=own_load/force.sum(1).clamp(min=1)
    own_speed=speed.gather(1,index)[:,0]
    ready=own&(own_load>=.55*total_weight)&(share>=.65)&(own_speed<=.06)&safe
    hold=torch.where(active&ready,hold+dt,torch.zeros_like(hold))
    completed=active&(hold>=.05-1e-6)
    quality=torch.minimum(own_load/(.55*total_weight),share/.65).clamp(0,1)*torch.exp(-(own_speed/.06).square())*active
    peak=torch.where(own,torch.zeros_like(peak),peak)
    return peak,active&~completed,hold,valid,completed,ready,quality,active,missing_time


def retention_step(age,hold,paid,lost,has_stance,good,dt):
    age=age+dt;active=has_stance&(age<=.15+1e-6)
    hold=torch.where(active&good,hold+dt,torch.zeros_like(hold))
    retained=active&(hold>=.1-1e-6)&~paid
    failed=active&~good&~lost&~paid
    return age,hold,paid|retained,lost|failed,retained,failed


def mirror_transfer_observations(obs):
    if obs.shape[-1]!=54:raise ValueError('Transfer policy expects 54 observations')
    result=obs.clone();result[...,:52]=mirror_catch_observations(obs[...,:52]);return result


def transfer_symmetry_augmentation(obs=None,actions=None,env=None):
    if obs is not None:
        mirrored=mirror_transfer_observations(obs) if isinstance(obs,torch.Tensor) else obs.apply(mirror_transfer_observations)
        obs=torch.cat((obs,mirrored),0)
    if actions is not None:actions=torch.cat((actions,mirror_action_tensor(actions)),0)
    return obs,actions


def initialize_transfer_actor(runner,checkpoint,model_usd,allowed_profiles=('catch','transfer')):
    checkpoint=Path(checkpoint).expanduser().resolve();meta=json.loads((checkpoint.parent/'task_config.json').read_text())
    if meta.get('g1_profile') not in allowed_profiles or meta.get('observation_space') not in (52,54):raise ValueError('Incompatible source actor')
    if Path(meta['model_usd']).resolve()!=Path(model_usd).resolve():raise ValueError('Source model differs')
    saved=torch.load(str(checkpoint),map_location=runner.device,weights_only=False)['model_state_dict'];current=runner.alg.policy.state_dict();copied=[]
    for name,value in saved.items():
        if not (name.startswith('actor.') or name in ('log_std','std')):continue
        if name=='actor.0.weight' and value.shape[1]==52 and current[name].shape[1]==54:
            padded=torch.zeros_like(current[name]);padded[:,:52]=value;value=padded
        if name not in current or value.shape!=current[name].shape:raise ValueError('Actor shape mismatch '+name)
        current[name]=value;copied.append(name)
    if not any(n.startswith('actor.') for n in copied):raise ValueError('No actor weights')
    runner.alg.policy.load_state_dict(current,strict=True);return copied


class LoadTransferTask(SupportCatchTask):
    def __init__(self,env,path,usd_path):
        super().__init__(env,path,usd_path)
        n=env.num_envs;device=env.device
        self.contact_missing=torch.zeros(n,device=device);self.transfer_best=torch.zeros(n,device=device);self.transfer_quality=torch.zeros_like(self.transfer_best)
        self.transfer_phase=torch.zeros(n,device=device,dtype=torch.bool);self.load_ready=torch.zeros_like(self.transfer_phase);self.contact_lost=torch.zeros_like(self.transfer_phase)
        self.stance_side=torch.full((n,),-1,device=device,dtype=torch.long)
        self.retention_age=torch.zeros(n,device=device);self.retention_hold=torch.zeros_like(self.retention_age)
        self.retention_paid=torch.zeros_like(self.transfer_phase);self.retention_lost=torch.zeros_like(self.transfer_phase)

    def reset(self,env_ids,state_indices=None):
        super().reset(env_ids,state_indices)
        for name in ('contact_missing','transfer_best','transfer_quality','retention_age','retention_hold'):getattr(self,name)[env_ids]=0
        for name in ('transfer_phase','load_ready','contact_lost','retention_paid','retention_lost'):getattr(self,name)[env_ids]=False
        self.stance_side[env_ids]=-1

    def observation_features(self):
        return torch.cat((super().observation_features(),self.pending.float()[:,None],(self.hold/.05).clamp(0,1)[:,None]),1)

    def update_events(self):
        e=self.env;d=e.robot.data
        point=torch.stack([s.data.contact_pos_w[:,0,0,:] for s in e._foot_sensors],1)
        velocity,_=contact_point_velocity(d.body_link_pos_w[:,e._feet_ids],d.body_link_lin_vel_w[:,e._feet_ids],d.body_link_ang_vel_w[:,e._feet_ids],point)
        loads=torch.stack([s.data.force_matrix_w[:,0,0,2].clamp(min=0) for s in e._foot_sensors],1)
        safe=(-d.projected_gravity_b[:,2]>math.cos(math.radians(25)))&(d.root_pos_w[:,2]-e.scene.env_origins[:,2]>.26)&~e._physical_fall_mask
        was_pending=self.pending.clone()
        (self.peak,self.pending,self.hold,self.valid,self.just_success,self.load_ready,self.transfer_quality,self.transfer_phase,self.contact_missing)=transfer_event_step(
            e._foot_contact,self.goal,sole_heights(e),e._touchdown_air_time,e._foot_forward_advance,e._landing_lead,safe,
            loads,velocity[:,:,:2].norm(dim=-1),self.peak,self.pending,self.hold,self.total_weight,e.step_dt,self.contact_missing)
        self.contact_lost=was_pending&~self.pending&~self.just_success&~e._foot_contact.gather(1,self.goal[:,None])[:,0]&safe
        self.step_completed.copy_(self.just_success);self.success.zero_()

    def reward(self,common,normal_forces):
        e=self.env;goal=self.goal.clone();event=self.step_completed.clone();phase=self.transfer_phase.clone();hold=self.hold.clone()
        increment=(self.transfer_quality-self.transfer_best).clamp(min=0)
        self.transfer_best=torch.maximum(self.transfer_best,self.transfer_quality)
        point=torch.stack([s.data.contact_pos_w[:,0,0,:] for s in e._foot_sensors],1)
        velocity,_=contact_point_velocity(e.robot.data.body_link_pos_w[:,e._feet_ids],e.robot.data.body_link_lin_vel_w[:,e._feet_ids],e.robot.data.body_link_ang_vel_w[:,e._feet_ids],point)
        speed=velocity[:,:,:2].norm(dim=-1);own_speed=speed.gather(1,goal[:,None])[:,0]
        angular=e.robot.data.root_ang_vel_b
        penalties={'transfer_slip':.3*(own_speed/.06).square().clamp(max=4)*phase*e._foot_contact.gather(1,goal[:,None])[:,0],
            'transfer_pitch_rate':.2*angular[:,1].square()*phase,
            'transfer_roll_rate':.1*angular[:,0].square()*phase}
        # Following a confirmed transfer, verify that the new stance persists.
        index=self.stance_side.clamp(min=0)[:,None]
        contact=e._foot_contact.gather(1,index)[:,0]
        own=normal_forces.gather(1,index)[:,0]
        share=own/normal_forces.sum(1).clamp(min=1)
        good=contact&(own>=.5*self.total_weight)&(share>=.6)&(speed.gather(1,index)[:,0]<=.06)&~e._physical_fall_mask
        (self.retention_age,self.retention_hold,self.retention_paid,self.retention_lost,retained,lost)=retention_step(
            self.retention_age,self.retention_hold,self.retention_paid,self.retention_lost,self.stance_side>=0,good,e.step_dt)
        value=super().reward(common,normal_forces)
        value+=.5*increment-.25*self.contact_lost.float()+.2*retained.float()-.5*lost.float()-sum(penalties.values())*e.step_dt
        for k,v in penalties.items():e.extras['log']['Penalty/'+k]=v.mean()
        e.extras['log'].update({'Transfer/quality_improvement':increment.mean(),'Transfer/pending_fraction':phase.float().mean(),
            'Transfer/load_ready_fraction':(phase&self.load_ready).float().mean(),'Transfer/hold_s':hold.mean(),
            'Transfer/confirmed_event':event.float().mean(),'Transfer/contact_lost_event':self.contact_lost.float().mean(),
            'Transfer/retained_event':retained.float().mean(),'Transfer/retention_lost_event':lost.float().mean()})
        if hasattr(e,'_eval_snapshot'):
            e._eval_snapshot.update(transfer_pending=phase,transfer_load_ready=self.load_ready.clone(),transfer_hold_s=hold,transfer_confirmed_event=event,
                transfer_receiving_side=goal,transfer_quality=self.transfer_quality.clone())
        ids=event.nonzero(as_tuple=False).flatten()
        if len(ids):
            self.contact_missing[ids]=0;self.transfer_best[ids]=0;self.transfer_quality[ids]=0
            self.stance_side[ids]=goal[ids];self.retention_age[ids]=0;self.retention_hold[ids]=0
            self.retention_paid[ids]=False;self.retention_lost[ids]=False
            # This changes only clock observations, never joint/root state.
            e._gait_phase[ids]=.5*self.goal[ids].float()
        return value
