"""Keep v21's incidental stepping and learn two loaded alternating touchdowns."""
import json,math
from pathlib import Path
import torch
from humanoid_loadshift_task import (LoadShiftTask,configure_loadshift_policy,
    mirror_loadshift_observations,SETTINGS as BASE_SETTINGS,WEIGHTS as BASE_WEIGHTS,MATERIAL)
from humanoid_loadshift_control import desired_share
from humanoid_step_reference import mirror_action_tensor

SETTINGS={**BASE_SETTINGS,'task_goal':'two forward alternating loaded touchdowns and 100ms receiving support',
 'success_is_walking':False,'fresh_training':False,'actor_initialization':'v21 actor preserved; 9 extra input columns zero; critic/optimizer fresh',
 'observation_space':67,'min_air_s':.05,'min_peak_clearance_m':.004,'min_supported_clear_air_s':2/60,
 'min_foot_advance_m':.01,'min_body_advance_m':.005,'min_foot_lead_m':-.005,'max_stance_slip_per_swing_m':.02,
 'receiving_load_min_body_weight':.35,'receiving_load_share_min':.4,'receiving_slip_max_m_s':.06,
 'receiving_hold_s':.05,'pending_max_age_s':.25,'pending_max_slide_m':.01,
 'post_second_hold_s':.1,'post_first_controller_target_share':.70,'source_task_share_before_first_step':.85,'legacy_policy_command_m_s':0.,'forward_reward_target_m_s':.05}
SETTINGS.pop('support_hold_s',None)
SETTINGS.pop('target_load_share',None)
WEIGHTS={k:v for k,v in BASE_WEIGHTS.items() if k not in ('load_tracking','com_alignment')}
WEIGHTS.update(forward_progress=.5,expected_clearance=.15,feet_slide=3.)
EVENT_WEIGHTS={'first_loaded_step':1.,'second_loaded_step':2.,'two_step_support_success':4.,'physical_failure':2.,'timeout_cost':.5}


def forward_touchdown_candidates(touchdown,air,peak,supported_air,stance_slip,advance,body_advance,lead,last_side,safe):
    sides=torch.arange(2,device=touchdown.device)[None]
    return (touchdown&(air>=.05-1e-6)&(peak>=.004)&(supported_air>=2/60-1e-6)
        &(stance_slip<=.02)&(advance>=.01)&(body_advance>=.005)&(lead>=-.005)
        &((last_side[:,None]<0)|(sides!=last_side[:,None]))&safe[:,None])


def receiving_ready(contact,loads,speed,side,weight,safe):
    index=side.clamp(min=0)[:,None];own=loads.gather(1,index)[:,0]
    return ((side>=0)&contact.gather(1,index)[:,0]&(own>=.35*weight)
        &(own/loads.sum(1).clamp(min=1)>=.4)&(speed.gather(1,index)[:,0]<=.06)&safe)



def supported_clearance_rate(height,air,contact,loads,last_side,weight,safe):
    expected=torch.where(last_side>=0,1-last_side,torch.zeros_like(last_side))
    mask=torch.nn.functional.one_hot(expected,2).bool()|(last_side<0)[:,None]
    support=contact.flip(1)&(loads.flip(1)>=.35*weight)
    gate=((~contact)&support&mask).float()
    shape=(height/.01).clamp(0,1)*torch.exp(-((height-.03).clamp(min=0)/.02).square())
    return .15*(shape*gate*(1-air/.3).clamp(0,1)).sum(1)*safe

def mirror_two_step_observations(obs):
    if obs.shape[-1]!=67:raise ValueError('Two-step expects 67 observations')
    out=obs.clone();out[...,:58]=mirror_loadshift_observations(obs[...,:58])
    for a,b in ((58,60),(60,62),(63,65)):out[...,a:b]=obs[...,a:b].flip((-1,))
    return out


def two_step_symmetry_augmentation(obs=None,actions=None,env=None):
    if obs is not None:
        mirrored=mirror_two_step_observations(obs) if isinstance(obs,torch.Tensor) else obs.apply(mirror_two_step_observations)
        obs=torch.cat((obs,mirrored),0)
    if actions is not None:actions=torch.cat((actions,mirror_action_tensor(actions)),0)
    return obs,actions


def initialize_two_step_actor(runner,checkpoint,model_usd):
    checkpoint=Path(checkpoint).expanduser().resolve();meta=json.loads((checkpoint.parent/'task_config.json').read_text())
    if (meta.get('g1_profile'),meta.get('observation_space')) not in (('loadshift',58),('twostep',67)):raise ValueError('Source must be v21 loadshift or twostep')
    if Path(meta['model_usd']).resolve()!=Path(model_usd).resolve():raise ValueError('Source model differs')
    configure_loadshift_policy(runner)
    saved=torch.load(str(checkpoint),map_location=runner.device,weights_only=False)['model_state_dict'];current=runner.alg.policy.state_dict();copied=[]
    for name,value in saved.items():
        if not (name.startswith('actor.') or name in ('std','log_std')):continue
        if name=='actor.0.weight' and value.shape[1]==58 and current[name].shape[1]==67:
            padded=torch.zeros_like(current[name]);padded[:,:58]=value;value=padded
        if name not in current or value.shape!=current[name].shape:raise ValueError('Actor shape mismatch '+name)
        current[name]=value;copied.append(name)
    if not any(k.startswith('actor.') for k in copied):raise ValueError('No source actor parameters')
    runner.alg.policy.load_state_dict(current,strict=True);return copied


class TwoStepTask(LoadShiftTask):
    def __init__(self,env,path,usd_path):
        super().__init__(env,path,usd_path)
        n=env.num_envs;device=env.device
        for name in ('air','peak_clearance','supported_air','stance_slip','foot_origin','body_origin'):
            setattr(self,name,torch.zeros(n,2,device=device))
        self.previous_contact=torch.ones(n,2,device=device,dtype=torch.bool)
        for name in ('last_side','pending_side'):setattr(self,name,torch.full((n,),-1,device=device,dtype=torch.long))
        self.step_count=torch.zeros(n,device=device,dtype=torch.long)
        for name in ('pending_hold','pending_age','pending_slide','two_hold'):setattr(self,name,torch.zeros(n,device=device))
        self.loaded_step_event=torch.zeros(n,device=device,dtype=torch.bool)
        self.landed_side=torch.full((n,),-1,device=device,dtype=torch.long)

    def reset(self,env_ids,state_indices=None):
        super().reset(env_ids,state_indices)
        for name in ('air','peak_clearance','supported_air','stance_slip','foot_origin','body_origin','pending_hold','pending_age','pending_slide','two_hold','step_count'):
            getattr(self,name)[env_ids]=0
        for name in ('last_side','pending_side','landed_side'):getattr(self,name)[env_ids]=-1
        self.previous_contact[env_ids]=True;self.loaded_step_event[env_ids]=False

    def target_share(self):
        return torch.where(self.step_count>0,torch.full_like(self.elapsed(),.70),desired_share(self.elapsed()))

    def observation_features(self):
        expected=torch.where(self.last_side>=0,1-self.last_side,torch.zeros_like(self.last_side))
        expected_onehot=torch.nn.functional.one_hot(expected,2).float()*(self.last_side>=0)[:,None]
        pending_onehot=torch.nn.functional.one_hot(self.pending_side.clamp(min=0),2).float()*(self.pending_side>=0)[:,None]
        return torch.cat((super().observation_features(),expected_onehot,pending_onehot,
            (self.step_count.float()/2).clamp(0,1)[:,None],(self.air/.3).clamp(0,1),
            (self.pending_hold/.05).clamp(0,1)[:,None],(self.two_hold/.1).clamp(0,1)[:,None]),1)

    def update_events(self):
        e=self.env;d=e.robot.data;loads,speed,height=self.state();contact=e._foot_contact
        body=(d.root_pos_w*e._episode_heading).sum(1);feet=(self.foot_centers()*e._episode_heading[:,None]).sum(2)
        safe=(-d.projected_gravity_b[:,2]>math.cos(math.radians(25)))&(d.root_pos_w[:,2]-e.scene.env_origins[:,2]>.26)&~e._physical_fall_mask
        landing_safe=safe&(d.root_lin_vel_w[:,2]>=-.15)
        lift=self.previous_contact&~contact
        for name in ('air','peak_clearance','supported_air','stance_slip'):getattr(self,name)[lift]=0
        self.foot_origin=torch.where(lift,feet,self.foot_origin);self.body_origin=torch.where(lift,body[:,None],self.body_origin)
        airborne=~contact
        self.air+=airborne.float()*e.step_dt
        self.peak_clearance=torch.where(airborne,torch.maximum(self.peak_clearance,height),self.peak_clearance)
        support=contact.flip(1)&(loads.flip(1)>=.35*self.total_weight)&safe[:,None]
        self.supported_air+=(airborne&support&(height>=.004)).float()*e.step_dt
        self.stance_slip+=speed.flip(1)*contact.flip(1)*airborne*e.step_dt
        touchdown=~self.previous_contact&contact
        candidates=forward_touchdown_candidates(touchdown,self.air,self.peak_clearance,self.supported_air,self.stance_slip,
            feet-self.foot_origin,body[:,None]-self.body_origin,feet-feet.flip(1),self.last_side,landing_safe)
        can_start=(self.pending_side<0)&(self.step_count<getattr(self,'max_steps',2))&candidates.any(1)
        score=torch.where(candidates,feet-self.foot_origin,torch.full_like(feet,-1e6))
        side=score.argmax(1);self.pending_side=torch.where(can_start,side,self.pending_side)
        for name in ('pending_age','pending_hold','pending_slide'):getattr(self,name)[can_start]=0
        pending=self.pending_side>=0;idx=self.pending_side.clamp(min=0)[:,None]
        self.pending_age+=pending.float()*e.step_dt
        self.pending_slide+=speed.gather(1,idx)[:,0]*contact.gather(1,idx)[:,0]*pending*e.step_dt
        valid=pending&landing_safe&contact.gather(1,idx)[:,0]&(self.pending_age<=.25+1e-6)&(self.pending_slide<=.01)
        ready=receiving_ready(contact,loads,speed,self.pending_side,self.total_weight,landing_safe)&valid
        self.pending_hold=torch.where(ready,self.pending_hold+e.step_dt,torch.zeros_like(self.pending_hold))
        event=valid&(self.pending_hold>=.05-1e-6)
        self.loaded_step_event.copy_(event);self.landed_side=torch.where(event,self.pending_side,torch.full_like(self.pending_side,-1))
        self.step_count+=event.long();self.last_side=torch.where(event,self.pending_side,self.last_side)
        self.goal=torch.where(event,self.pending_side,self.goal)
        self.pending_side=torch.where(valid&~event,self.pending_side,torch.full_like(self.pending_side,-1))
        # After the second step, verify the new receiving foot really supports it.
        receiving=receiving_ready(contact,loads,speed,self.last_side,self.total_weight,landing_safe)
        own=loads.gather(1,self.last_side.clamp(min=0)[:,None])[:,0]
        receiving&=(own>=.5*self.total_weight)&(own/loads.sum(1).clamp(min=1)>=.5)
        self.two_hold=torch.where((self.step_count>=2)&receiving,self.two_hold+e.step_dt,torch.zeros_like(self.two_hold))
        self.success.copy_(self.two_hold>=.1-1e-6);self.just_success.copy_(self.success)
        self.step_completed.copy_(event);self.valid.zero_();self.pending.zero_()
        self.previous_contact.copy_(contact)
        self.air=torch.where(contact,torch.zeros_like(self.air),self.air)

    def reward(self,common,normal_forces):
        e=self.env;d=e.robot.data;loads,speed,h=self.state()
        safe=(-common[2][:,2]>math.cos(math.radians(25)))&(common[3]>.26)&~e._physical_fall_mask
        total=loads.sum(1);bearing=total>=.7*self.total_weight
        vx=(d.root_lin_vel_w*e._episode_heading).sum(1)
        slip=(speed*loads).sum(1)/total.clamp(min=1)
        progress=.5*(vx/.05).clamp(-1,1)*safe*bearing*torch.exp(-(slip/.06).square())
        clearance=supported_clearance_rate(h,self.air,e._foot_contact,loads,self.last_side,self.total_weight,safe)
        penalties={'flat_orientation':common[2][:,:2].square().sum(1),'angular_velocity':.05*common[1].square().sum(1),
            'vertical_velocity':d.root_lin_vel_w[:,2].square(),'height':5*(common[3]-.315).square(),
            'feet_slide':3*(speed*e._foot_contact).sum(1),'action_rate':.01*(e.raw_actions-e.previous_raw_actions).square().sum(1),
            'joint_velocity':.0005*common[9].square().sum(1),'time_cost':torch.full_like(vx,.05)}
        step_bonus=self.loaded_step_event.float()*self.step_count.float().clamp(max=2)
        value=(progress+clearance-sum(penalties.values()))*e.step_dt+step_bonus+4*self.success.float()-2*e._physical_fall_mask.float()-.5*(e.reset_time_outs&~self.success).float()
        e.extras['log']={**{'Penalty/'+k:v.mean() for k,v in penalties.items()},'Reward/forward_progress':progress.mean(),'Reward/expected_clearance':clearance.mean(),
            'TwoStep/loaded_step_event':self.loaded_step_event.float().mean(),'TwoStep/steps_in_episode':self.step_count.float().mean(),
            'TwoStep/success_event':self.success.float().mean(),'TwoStep/receiving_hold_s':self.pending_hold.mean(),
            'TwoStep/post_second_hold_s':self.two_hold.mean(),'TwoStep/stance_slip_m_s':slip.mean(),
            'TwoStep/controller_target_share':self.target_share().mean(),'TwoStep/action_clip_fraction':(e.raw_actions.abs()>=.999).float().mean()}
        if hasattr(e,'_eval_snapshot'):
            e._eval_snapshot.update(twostep_count=self.step_count.clone(),twostep_loaded_event=self.loaded_step_event.clone(),twostep_landed_side=self.landed_side.clone(),
                twostep_pending_side=self.pending_side.clone(),twostep_receiving_hold_s=self.pending_hold.clone(),twostep_post_second_hold_s=self.two_hold.clone(),twostep_success_event=self.success.clone())
        return value
