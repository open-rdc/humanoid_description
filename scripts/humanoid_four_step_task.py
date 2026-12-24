"""Continue the v22 gait for four alternating loaded steps, without early stop."""
import json
from pathlib import Path
import torch
from humanoid_two_step_task import TwoStepTask,SETTINGS as BASE_SETTINGS,WEIGHTS as BASE_WEIGHTS,EVENT_WEIGHTS as BASE_EVENTS,two_step_symmetry_augmentation
from humanoid_grip_task import MATERIAL

SETTINGS={**BASE_SETTINGS,'episode_length_s':6.,'task_goal':'four alternating forward loaded landings then100ms receiving support',
 'max_steps':4,'actor_initialization':'v22 actor retained; counter/time input weights rescaled; critic/optimizer fresh',
 'receiving_progress_bonus_per_step':.15,'success_is_walking':False}
WEIGHTS={**BASE_WEIGHTS}
EVENT_WEIGHTS={**BASE_EVENTS,'third_loaded_step':2.,'fourth_loaded_step':2.,'receiving_progress_max_per_step':.15}
EVENT_WEIGHTS['four_step_support_success']=EVENT_WEIGHTS.pop('two_step_support_success')


def receiving_progress_quality(contact,loads,speed,side,weight,safe):
    index=side.clamp(min=0)[:,None];own=loads.gather(1,index)[:,0]
    share=own/loads.sum(1).clamp(min=1)
    return (torch.minimum(own/(.35*weight),share/.4).clamp(0,1)
        *torch.exp(-(speed.gather(1,index)[:,0]/.06).square())
        *contact.gather(1,index)[:,0]*(side>=0)*safe)


def initialize_four_step_actor(runner,checkpoint,model_usd):
    checkpoint=Path(checkpoint).expanduser().resolve();meta=json.loads((checkpoint.parent/'task_config.json').read_text())
    if (meta.get('g1_profile'),meta.get('observation_space')) not in (('twostep',67),('fourstep',67)):raise ValueError('Source must be v22 twostep or fourstep')
    # Reuse the established source/model/actor shape validation without changing
    # the source metadata on disk.
    if Path(meta['model_usd']).resolve()!=Path(model_usd).resolve():raise ValueError('Source model differs')
    from humanoid_loadshift_task import configure_loadshift_policy
    configure_loadshift_policy(runner)
    saved=torch.load(str(checkpoint),map_location=runner.device,weights_only=False)['model_state_dict'];current=runner.alg.policy.state_dict();copied=[]
    for name,value in saved.items():
        if not (name.startswith('actor.') or name in ('std','log_std')):continue
        if name not in current or current[name].shape!=value.shape:raise ValueError('Actor shape mismatch '+name)
        current[name]=value;copied.append(name)
    if not any(k.startswith('actor.') for k in copied):raise ValueError('No source actor')
    runner.alg.policy.load_state_dict(current,strict=True)
    if meta['g1_profile']=='twostep':
        # v22 count/2 and elapsed/4 -> v23 count/4 and elapsed/6.
        with torch.no_grad():
            runner.alg.policy.actor[0].weight[:,62].mul_(2.)
            runner.alg.policy.actor[0].weight[:,56].mul_(1.5)
    return copied


class FourStepTask(TwoStepTask):
    def __init__(self,env,path,usd_path):
        super().__init__(env,path,usd_path);self.max_steps=4
        self.receiving_best=torch.zeros(env.num_envs,device=env.device)

    def reset(self,env_ids,state_indices=None):
        super().reset(env_ids,state_indices);self.receiving_best[env_ids]=0

    def observation_features(self):
        features=super().observation_features()
        # Extras begin after the compatible58-vector prefix.
        features[:,24]=self.step_count.float().clamp(max=4)/4  # full observation62
        features[:,18]=self.elapsed()/6  # full observation56
        return features

    def update_events(self):
        super().update_events()
        # Parent event logic is unchanged; only the terminal milestone moves.
        self.two_hold=torch.where(self.step_count>=4,self.two_hold,torch.zeros_like(self.two_hold))
        self.success.copy_(self.two_hold>=.1-1e-6);self.just_success.copy_(self.success)

    def reward(self,common,normal_forces):
        side=torch.where(self.loaded_step_event,self.landed_side,self.pending_side)
        loads,speed,_=self.state()
        safe=(-common[2][:,2]>.9063078)&(common[3]>.26)&~self.env._physical_fall_mask
        quality=receiving_progress_quality(self.env._foot_contact,loads,speed,side,self.total_weight,safe)
        delta=(quality-self.receiving_best).clamp(min=0)
        self.receiving_best=torch.maximum(self.receiving_best,quality)
        value=super().reward(common,normal_forces)+.15*delta
        self.receiving_best=torch.where(self.loaded_step_event,torch.zeros_like(self.receiving_best),self.receiving_best)
        e=self.env
        for key in list(e.extras['log']):
            if key.startswith('TwoStep/'):
                e.extras['log']['FourStep/'+key.removeprefix('TwoStep/')]=e.extras['log'].pop(key)
        e.extras['log'].update({'FourStep/loaded_step_event':self.loaded_step_event.float().mean(),
            'FourStep/steps_in_episode':self.step_count.float().mean(),'FourStep/success_event':self.success.float().mean(),
            'FourStep/receiving_progress':delta.mean(),'FourStep/post_fourth_hold_s':self.two_hold.mean()})
        if hasattr(e,'_eval_snapshot'):
            e._eval_snapshot.update(fourstep_count=self.step_count.clone(),fourstep_success_event=self.success.clone(),fourstep_receiving_progress=delta.clone())
        return value
