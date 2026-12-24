"""Alternating steps from real grounded starts; no support in any rollout."""
import torch
from humanoid_grip_task import (LandingGripTask, SETTINGS as GRIP_SETTINGS,
                               WEIGHTS, EVENT_WEIGHTS as GRIP_EVENTS, MATERIAL)

SETTINGS={**GRIP_SETTINGS,'episode_length_s':4.,'step_bonuses':[1.,2.,3.],
          'touchdown_bonus':.3,'support_during_learning':False,
          'termination':'physical_failure_or_4s_timeout',
          'reset_distribution':'grounded_after_support_removed'}
SETTINGS.pop('success_bonus',None)
EVENT_WEIGHTS={**GRIP_EVENTS,'completed_step_first':1.,'completed_step_second':2.,
               'completed_step_later':3.,'touchdown_bonus':.3}
EVENT_WEIGHTS.pop('success_bonus',None)


def alternating_step_transition(goal,count,event):
    next_count=count+event.long()
    next_goal=torch.where(event,1-goal,goal)
    bonus=torch.minimum(next_count,torch.full_like(next_count,3)).float()*event
    return next_goal,next_count,bonus


class GroundedWalkTask(LandingGripTask):
    def __init__(self,env,path,usd_path):
        super().__init__(env,path,usd_path)
        if self.bank.get('kind')!='grounded_prepared_start':raise ValueError('Expected grounded prepared-state bank')
        self.completed_steps=torch.zeros(env.num_envs,device=env.device,dtype=torch.long)
        self.step_completed=torch.zeros(env.num_envs,device=env.device,dtype=torch.bool)
        if env.robot.permanent_wrench_composer.active:raise RuntimeError('External support present at task creation')

    def reset(self,env_ids,state_indices=None):
        super().reset(env_ids,state_indices)
        self.completed_steps[env_ids]=0;self.step_completed[env_ids]=False
        self.env._last_touchdown[env_ids]=-1;self.env._last_qualified_side[env_ids]=-1
        if self.env.robot.permanent_wrench_composer.active:raise RuntimeError('Support must never be active in grounded training')

    def update_events(self):
        super().update_events()
        self.step_completed.copy_(self.just_success)
        # A completed step changes goal without terminating/resetting physics.
        self.success.zero_()

    def observation_features(self):
        features=super().observation_features()
        features[:,-1]=self.env.episode_length_buf.float()*self.env.step_dt/4.
        return features

    def reward(self,common,normal_forces):
        e=self.env
        if e.robot.permanent_wrench_composer.active:raise RuntimeError('External support during rollout')
        new_touch=self.valid&~self.touch_paid
        event=self.step_completed.clone()
        value=super().reward(common,normal_forces)
        next_goal,next_count,bonus=alternating_step_transition(self.goal,self.completed_steps,event)
        value+=bonus-4.*event.float()-.7*new_touch.float()
        value+=.5*(e.reset_time_outs & (next_count>0)).float()
        self.completed_steps.copy_(next_count)
        e.extras['log']['Walk/completed_step_event']=event.float().mean()
        e.extras['log']['Walk/steps_in_episode']=next_count.float().mean()
        e.extras['log']['Walk/two_steps_fraction']=(next_count>=2).float().mean()
        e.extras['log']['Startup/external_support_active']=value.new_zeros(())
        if hasattr(e,'_eval_snapshot'):
            e._eval_snapshot['completed_step_event']=event.clone()
            e._eval_snapshot['completed_steps']=next_count.clone()
            e._eval_snapshot['external_support_active']=torch.zeros_like(event)
        ids=event.nonzero(as_tuple=False).flatten()
        if len(ids):
            e._last_qualified_side[ids]=self.goal[ids]
            self.goal[ids]=next_goal[ids]
            for name in ('peak','hold','credited_air'):getattr(self,name)[ids]=0
            for name in ('pending','valid','just_success','touch_paid','air_paid'):getattr(self,name)[ids]=False
            forces=normal_forces[ids].clamp(min=0)*e._foot_contact[ids]
            self.unloading_best[ids]=forces.gather(1,1-self.goal[ids,None])[:,0]/forces.sum(1).clamp(min=1)
        return value
