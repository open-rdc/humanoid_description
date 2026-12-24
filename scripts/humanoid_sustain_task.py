"""Continue the v23 gait for6 seconds; milestones never terminate physics."""
import json
from pathlib import Path
import torch
from humanoid_four_step_task import FourStepTask,SETTINGS as BASE_SETTINGS,WEIGHTS,EVENT_WEIGHTS as BASE_EVENTS
from humanoid_two_step_task import mirror_two_step_observations
from humanoid_step_reference import mirror_action_tensor
from humanoid_grip_task import MATERIAL

SETTINGS={**BASE_SETTINGS,'task_goal':'continue alternating loaded walking for6s without goal-triggered reset',
 'early_success_termination':False,'max_steps':10000,'observation_space':69,
 'actor_initialization':'v23 actor retained;2 new input columns zero; critic/optimizer fresh',
 'four_step_milestone_one_time':True,'horizon_s':6.,'success_is_walking':False}
EVENT_WEIGHTS={**BASE_EVENTS,'four_step_milestone_bonus':4.}
EVENT_WEIGHTS.pop('four_step_support_success',None)


def milestone_once(condition,paid):return condition&~paid,paid|condition


def mirror_sustain_observations(obs):
    if obs.shape[-1]!=69:raise ValueError('Sustain expects69 observations')
    out=obs.clone();out[...,:67]=mirror_two_step_observations(obs[...,:67]);return out


def sustain_symmetry_augmentation(obs=None,actions=None,env=None):
    if obs is not None:
        mirrored=mirror_sustain_observations(obs) if isinstance(obs,torch.Tensor) else obs.apply(mirror_sustain_observations)
        obs=torch.cat((obs,mirrored),0)
    if actions is not None:actions=torch.cat((actions,mirror_action_tensor(actions)),0)
    return obs,actions


def initialize_sustain_actor(runner,checkpoint,model_usd):
    from humanoid_loadshift_task import configure_loadshift_policy
    checkpoint=Path(checkpoint).expanduser().resolve();meta=json.loads((checkpoint.parent/'task_config.json').read_text())
    if (meta.get('g1_profile'),meta.get('observation_space')) not in (('fourstep',67),('sustain',69)):raise ValueError('Source must be v23 or sustain')
    if Path(meta['model_usd']).resolve()!=Path(model_usd).resolve():raise ValueError('Source model differs')
    configure_loadshift_policy(runner)
    saved=torch.load(str(checkpoint),map_location=runner.device,weights_only=False)['model_state_dict'];current=runner.alg.policy.state_dict();copied=[]
    for name,value in saved.items():
        if not (name.startswith('actor.') or name in ('log_std','std')):continue
        if name=='actor.0.weight' and value.shape[1]==67 and current[name].shape[1]==69:
            padded=torch.zeros_like(current[name]);padded[:,:67]=value;value=padded
        if name not in current or value.shape!=current[name].shape:raise ValueError('Actor shape mismatch '+name)
        current[name]=value;copied.append(name)
    if not any(k.startswith('actor.') for k in copied):raise ValueError('No source actor')
    runner.alg.policy.load_state_dict(current,strict=True);return copied


class SustainTask(FourStepTask):
    def __init__(self,env,path,usd_path):
        super().__init__(env,path,usd_path);self.max_steps=10000
        self.milestone_paid=torch.zeros(env.num_envs,device=env.device,dtype=torch.bool)
        self.milestone_event=torch.zeros_like(self.milestone_paid)

    def reset(self,env_ids,state_indices=None):
        super().reset(env_ids,state_indices);self.milestone_paid[env_ids]=False;self.milestone_event[env_ids]=False

    def observation_features(self):
        return torch.cat((super().observation_features(),(self.step_count.float()/12).clamp(0,1)[:,None],self.milestone_paid.float()[:,None]),1)

    def update_events(self):
        super().update_events()
        self.milestone_event,self.milestone_paid=milestone_once(self.success,self.milestone_paid)
        # Physical fall and6s timeout remain; a milestone cannot reset the robot.
        self.success.zero_();self.just_success.zero_()

    def reward(self,common,normal_forces):
        value=super().reward(common,normal_forces)
        e=self.env
        completed=e.reset_time_outs&~e._physical_fall_mask
        # Preserve the old +4 once, and avoid calling a full-horizon episode with
        # >=4 loaded steps an unsuccessful timeout. Add no new reward terms.
        value+=4*self.milestone_event.float()+.5*(completed&(self.step_count>=4)).float()
        for key in list(e.extras['log']):
            if key.startswith('FourStep/'):
                e.extras['log']['Continue/'+key.removeprefix('FourStep/')]=e.extras['log'].pop(key)
        e.extras['log'].update({'Continue/milestone_event':self.milestone_event.float().mean(),
            'Continue/milestone_paid_fraction':self.milestone_paid.float().mean(),
            'Continue/completed_6s_event':completed.float().mean(),
            'Continue/success_event':(completed&(self.step_count>=4)).float().mean()})
        if hasattr(e,'_eval_snapshot'):
            e._eval_snapshot.update(continue_count=self.step_count.clone(),continue_milestone_event=self.milestone_event.clone(),
                continue_milestone_paid=self.milestone_paid.clone(),continue_completed_6s=completed.clone())
        return value
