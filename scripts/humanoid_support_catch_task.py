"""Upright stance support and forward foot placement to receive moving COM."""
import json,math
from pathlib import Path
import torch
from humanoid_forward_walk_task import ForwardWalkTask,SETTINGS as FORWARD_SETTINGS,WEIGHTS as FORWARD_WEIGHTS,EVENT_WEIGHTS as FORWARD_EVENTS
from humanoid_grip_task import MATERIAL,mirror_grip_observations,contact_point_velocity
from humanoid_step_reference import mirror_action_tensor

SETTINGS={**FORWARD_SETTINGS,'torso_pitch_target_deg':0.,'landing_target_min_ahead_m':.015,
    'landing_target_max_ahead_m':.06,'landing_target_sigma_m':.025,
    'support_weight_fraction':.6,'capture_model':'sagittal COM + COM velocity * sqrt(COM height / gravity); bounded foot target',
    'placement_touchdown_bonus':.5,'second_forward_step_bonus':.75}
WEIGHTS={**FORWARD_WEIGHTS,'placement_progress':1.2,'stance_support':.3,
    'pitch_rate':.15,'capture_overshoot':.5,'unstable_liftoff':.4}
EVENT_WEIGHTS={**FORWARD_EVENTS,'placement_touchdown_bonus':.5,'second_forward_step_bonus':.75}


def bounded_landing_target(com_x,com_speed,height,support_x):
    capture=com_x+com_speed*torch.sqrt(height.clamp(.15,.55)/9.81)
    target=torch.maximum(support_x+.015,torch.minimum(capture+.005,support_x+.06))
    return capture,target


def placement_terms(goal_x,liftoff_x,target_x,clearance,own_contact,other_load,
                    support_speed,air_budget,safe,total_weight):
    support=((other_load/total_weight-.4)/.4).clamp(0,1)*safe
    bearing=(other_load>=.6*total_weight)&safe
    airborne=~own_contact
    clear=(clearance/.008).clamp(0,1)
    approach=torch.exp(-((goal_x-target_x)/.025).square())
    initial=torch.exp(-((liftoff_x-target_x)/.025).square())
    forward=((goal_x-liftoff_x)/.015).clamp(0,1)
    budget=(1-air_budget/.25).clamp(0,1)
    progress=1.2*(approach-initial).clamp(0,1)*forward*airborne*clear*bearing*budget
    stable=.3*torch.exp(-(support_speed/.03).square())*airborne*clear*support*budget
    unstable=.4*(1-other_load/(.6*total_weight)).clamp(0,1)*airborne*safe
    return progress,stable,unstable,approach


def mirror_catch_observations(obs):
    if obs.shape[-1]!=52:raise ValueError('Catch policy expects 52 observations')
    result=obs.clone();result[...,:46]=mirror_grip_observations(obs[...,:46])
    result[...,46:48]=obs[...,46:48].flip((-1,))
    result[...,48:50]=-obs[...,48:50].flip((-1,))
    return result


def catch_symmetry_augmentation(obs=None,actions=None,env=None):
    if obs is not None:
        mirrored=mirror_catch_observations(obs) if isinstance(obs,torch.Tensor) else obs.apply(mirror_catch_observations)
        obs=torch.cat((obs,mirrored),0)
    if actions is not None:actions=torch.cat((actions,mirror_action_tensor(actions)),0)
    return obs,actions


def initialize_catch_actor(runner,checkpoint,model_usd):
    checkpoint=Path(checkpoint).expanduser().resolve();meta=json.loads((checkpoint.parent/'task_config.json').read_text())
    if meta.get('g1_profile') not in ('advance','catch') or meta.get('observation_space') not in (46,52):raise ValueError('Incompatible source actor')
    if Path(meta['model_usd']).resolve()!=Path(model_usd).resolve():raise ValueError('Source model differs')
    saved=torch.load(str(checkpoint),map_location=runner.device,weights_only=False)['model_state_dict']
    current=runner.alg.policy.state_dict();copied=[]
    for name,value in saved.items():
        if not (name.startswith('actor.') or name in ('log_std','std')):continue
        if name=='actor.0.weight' and value.shape[1]==46 and current[name].shape[1]==52:
            padded=torch.zeros_like(current[name]);padded[:,:46]=value;value=padded
        if name not in current or value.shape!=current[name].shape:raise ValueError('Actor shape mismatch '+name)
        current[name]=value;copied.append(name)
    if not any(n.startswith('actor.') for n in copied):raise ValueError('No actor weights')
    runner.alg.policy.load_state_dict(current,strict=True);return copied


class SupportCatchTask(ForwardWalkTask):
    def __init__(self,env,path,usd_path):
        super().__init__(env,path,usd_path)
        from humanoid_kinematics import HumanoidKinematics
        kin=HumanoidKinematics(usd_path)
        self.local_centers=torch.tensor(__import__('numpy').array([p.mean(0) for p in kin.foot_points]),device=env.device,dtype=torch.float32)

    def geometry(self):
        from isaaclab.utils.math import quat_apply
        e=self.env;d=e.robot.data;heading=e._episode_heading
        com=(d.body_com_pos_w*e._body_mass_weights).sum(1)
        com_velocity=(d.body_com_lin_vel_w*e._body_mass_weights).sum(1)
        local=self.local_centers[None].expand(e.num_envs,-1,-1)
        centers=d.body_link_pos_w[:,e._feet_ids]+quat_apply(d.body_link_quat_w[:,e._feet_ids].reshape(-1,4),local.reshape(-1,3)).reshape(e.num_envs,2,3)
        x=(centers*heading[:,None]).sum(2);com_x=(com*heading).sum(1)
        support_x=x.gather(1,1-self.goal[:,None])[:,0]
        capture,target=bounded_landing_target(com_x,(com_velocity*heading).sum(1),com[:,2]-e.scene.env_origins[:,2],support_x)
        points=e._g1_sole_support_vertices;n=points.shape[1]
        q=d.body_link_quat_w[:,e._feet_ids,None,:].expand(-1,-1,n,-1)
        p=points[None].expand(e.num_envs,-1,-1,-1)
        rotated=quat_apply(q.reshape(-1,4),p.reshape(-1,3)).reshape(e.num_envs,2,n,3)
        front=(d.body_link_pos_w[:,e._feet_ids]*heading[:,None]).sum(2)+(rotated*heading[:,None,None]).sum(3).amax(2)
        return com,centers,x,capture,target,front

    def observation_features(self):
        e=self.env;com,centers,x,capture,target,front=self.geometry();heading=e._episode_heading
        lateral=torch.stack((-heading[:,1],heading[:,0],torch.zeros(e.num_envs,device=e.device)),1)
        relative=centers-com[:,None]
        x_features=((relative*heading[:,None]).sum(2)/.1).clamp(-3,3)
        y_features=((relative*lateral[:,None]).sum(2)/.15).clamp(-3,3)
        support_front=front.gather(1,1-self.goal[:,None])[:,0]
        goal_x=x.gather(1,self.goal[:,None])[:,0]
        return torch.cat((super().observation_features(),x_features,y_features,
            ((capture-support_front)/.05).clamp(-3,3)[:,None],((target-goal_x)/.1).clamp(-3,3)[:,None]),1)

    def reward(self,common,normal_forces):
        e=self.env;d=e.robot.data;goal=self.goal.clone();index=goal[:,None];other=1-index
        com,centers,x,capture,target,front=self.geometry()
        contact=common[4];height=common[5].gather(1,index)[:,0]
        safe=(-common[2][:,2]>math.cos(math.radians(25)))&(common[3]>.26)&~e._physical_fall_mask
        point=torch.stack([s.data.contact_pos_w[:,0,0,:] for s in e._foot_sensors],1)
        velocities,_=contact_point_velocity(d.body_link_pos_w[:,e._feet_ids],d.body_link_lin_vel_w[:,e._feet_ids],d.body_link_ang_vel_w[:,e._feet_ids],point)
        support_speed=velocities[:,:,:2].norm(dim=-1).gather(1,other)[:,0]
        load=normal_forces.gather(1,other)[:,0]*contact.gather(1,other)[:,0]
        goal_x=x.gather(1,index)[:,0]
        liftoff_link=(e._swing_foot_origin*e._episode_heading[:,None]).sum(2).gather(1,index)[:,0]
        current_link=(d.body_link_pos_w[:,e._feet_ids]*e._episode_heading[:,None]).sum(2).gather(1,index)[:,0]
        liftoff_x=liftoff_link+(goal_x-current_link)
        placement,stance,unstable,quality=placement_terms(goal_x,liftoff_x,target,height,contact.gather(1,index)[:,0],load,support_speed,self.credited_air,safe,self.total_weight)
        new_touch=self.valid&~self.touch_paid
        touch_bonus=.5*quality*new_touch*(self.supported_air>=.05-1e-6)*(normal_forces.gather(1,index)[:,0]>=.1*self.total_weight)
        bearing=contact&(normal_forces>=.1*self.total_weight)
        leading=torch.where(bearing,front,torch.full_like(front,-1e6)).amax(1)
        overshoot=((capture-leading-.005)/.04).clamp(0,3)
        overshoot_penalty=.5*overshoot.square()*bearing.any(1)*safe
        pitch_penalty=.15*d.root_ang_vel_b[:,1].square()*safe*bearing.any(1)
        previous_forward=self.forward_steps.clone()
        value=super().reward(common,normal_forces)
        forward_event=self.forward_steps>previous_forward
        second_bonus=.75*forward_event*(self.forward_steps==2)
        value+=(placement+stance-unstable-overshoot_penalty-pitch_penalty)*e.step_dt+touch_bonus+second_bonus
        e.extras['log'].update({'Reward/placement_progress':placement.mean(),'Reward/stance_support':stance.mean(),
            'Penalty/unstable_liftoff':unstable.mean(),'Penalty/capture_overshoot':overshoot_penalty.mean(),
            'Penalty/pitch_rate':pitch_penalty.mean(),'Placement/target_error_m':(target-goal_x).abs().mean(),
            'Placement/forward_touch_bonus':touch_bonus.mean(),'Placement/second_step_bonus':second_bonus.float().mean()})
        if hasattr(e,'_eval_snapshot'):
            e._eval_snapshot.update(landing_target_x_m=target.clone(),goal_foot_x_m=goal_x.clone(),capture_x_m=capture.clone(),com_forward_x_m=(com*e._episode_heading).sum(1))
        return value
