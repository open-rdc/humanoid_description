"""Learn actual bilateral-to-unilateral load transfer before walking again."""
import math
import torch
from humanoid_compact_handoff_task import CompactHandoffTask,configure_compact_policy
from humanoid_loadshift_control import LoadShiftController,desired_share
from humanoid_grip_task import contact_point_velocity,MATERIAL
from humanoid_landing_lift_task import sole_heights
from humanoid_step_reference import mirror_observations,mirror_action_tensor

SETTINGS={'episode_length_s':4.,'support_hold_s':.2,'target_load_share':.85,'load_ramp_s':1.,
 'action_scale':(.6,.6,.25,.25,.25,.25),'torque_cap_nm':7.5,'support_during_learning':False,
 'reset_distribution':'original_grounded_bank_only','task_goal':'bilateral stance to 200ms near-ground unilateral load support',
 'success_is_walking':False,'controller':'measured-load static motor feedforward EMA 0.2 plus bounded hip-roll load feedback',
 'feedback_gain_rad_per_share':.12,'feedback_limit_rad':.06,'actor_initialization':'fresh zero mean head, Gaussian std 0.35',
 'bounded_actor_mean':True,'fresh_training':True}
WEIGHTS={'load_tracking':1.,'com_alignment':.4,'flat_orientation':1.,'angular_velocity':.05,
 'vertical_velocity':1.,'height':5.,'feet_slide':2.,'action_rate':.01,'joint_velocity':.0005,'time_cost':.05}
EVENT_WEIGHTS={'best_load_progress':1.,'support_success':4.,'physical_failure':2.,'timeout_cost':.5}


def loadshift_qualified(contact,loads,speed,sole_height,goal,weight,height,gravity_z,vz,omega,fall):
    index=goal[:,None];own=loads.gather(1,index)[:,0];other=loads.gather(1,1-index)[:,0]
    total=loads.sum(1)
    return (contact.gather(1,index)[:,0]&(own/total.clamp(min=1)>=.85)&(own>=.75*weight)
        &(other<=.15*weight)&(total>=.8*weight)&(height>=.28)
        &(-gravity_z>math.cos(math.radians(20)))&(vz.abs()<.05)&(omega<.75)
        &(speed.gather(1,index)[:,0]<=.03)&(sole_height.gather(1,1-index)[:,0]<=.003)&~fall)


def mirror_loadshift_observations(obs):
    if obs.shape[-1]!=58:raise ValueError('Loadshift expects 58 observations')
    out=obs.clone();out[...,:32]=mirror_observations(obs[...,:32])
    for a,b in ((32,34),(34,36),(36,38),(38,40),(41,43)):
        out[...,a:b]=obs[...,a:b].flip((-1,))
    out[...,43:45]=-obs[...,43:45].flip((-1,));out[...,46]=-obs[...,46]
    out[...,48]=1-obs[...,48];out[...,50:56]=mirror_action_tensor(obs[...,50:56]);out[...,57]=-obs[...,57]
    return out


def loadshift_symmetry_augmentation(obs=None,actions=None,env=None):
    if obs is not None:
        mirrored=mirror_loadshift_observations(obs) if isinstance(obs,torch.Tensor) else obs.apply(mirror_loadshift_observations)
        obs=torch.cat((obs,mirrored),0)
    if actions is not None:actions=torch.cat((actions,mirror_action_tensor(actions)),0)
    return obs,actions


def configure_loadshift_policy(runner,fresh=False):
    configure_compact_policy(runner)
    if fresh:
        policy=runner.alg.policy;head=[m for m in policy.actor.modules() if isinstance(m,torch.nn.Linear)][-1]
        with torch.no_grad():
            head.weight.zero_();head.bias.zero_()
            if hasattr(policy,'log_std'):policy.log_std.fill_(math.log(.35))
            elif hasattr(policy,'std'):policy.std.fill_(.35)


class LoadShiftTask(CompactHandoffTask):
    def __init__(self,env,path,usd_path):
        super().__init__(env,path,usd_path)
        self.controller=LoadShiftController(env,usd_path)
        self.support_hold=torch.zeros(env.num_envs,device=env.device)
        self.best_load=torch.zeros_like(self.support_hold)
        self.load_progress=torch.zeros_like(self.support_hold)
        self.qualified=torch.zeros(env.num_envs,device=env.device,dtype=torch.bool)

    def reset(self,env_ids,state_indices=None):
        super().reset(env_ids,state_indices)
        self.support_hold[env_ids]=0;self.best_load[env_ids]=0;self.load_progress[env_ids]=0;self.qualified[env_ids]=False
        self.controller.reset(env_ids)

    def elapsed(self):return self.env.episode_length_buf.float()*self.env.step_dt

    def target_share(self):return desired_share(self.elapsed())

    def control_targets(self,previous):
        e=self.env
        feedback=self.controller.update(self.goal,self.target_share())
        desired=e._default_controlled_joint_pos+e._action_scale*e.actions
        desired[:,:2]+=feedback
        limits=e.robot.data.soft_joint_pos_limits[:,e._joint_ids]
        desired=desired.clamp(min=limits[...,0],max=limits[...,1])
        e._joint_targets.copy_(previous+(desired-previous).clamp(-e.cfg.max_target_speed*e.step_dt,e.cfg.max_target_speed*e.step_dt))

    def state(self):
        e=self.env;d=e.robot.data
        loads=torch.stack([s.data.force_matrix_w[:,0,0,2].clamp(min=0) for s in e._foot_sensors],1)*e._foot_contact
        points=torch.stack([s.data.contact_pos_w[:,0,0,:] for s in e._foot_sensors],1)
        velocity,_=contact_point_velocity(d.body_link_pos_w[:,e._feet_ids],d.body_link_lin_vel_w[:,e._feet_ids],d.body_link_ang_vel_w[:,e._feet_ids],points)
        return loads,velocity[:,:,:2].norm(dim=-1),sole_heights(e)

    def foot_centers(self):
        from isaaclab.utils.math import quat_apply
        e=self.env;d=e.robot.data
        local=self.local_centers[None].expand(e.num_envs,-1,-1)
        return d.body_link_pos_w[:,e._feet_ids]+quat_apply(d.body_link_quat_w[:,e._feet_ids].reshape(-1,4),local.reshape(-1,3)).reshape(e.num_envs,2,3)

    def observation_features(self):
        e=self.env;d=e.robot.data;heading=e._episode_heading
        lateral=torch.stack((-heading[:,1],heading[:,0],torch.zeros(e.num_envs,device=e.device)),1)
        com=(d.body_com_pos_w*e._body_mass_weights).sum(1);v=(d.body_com_lin_vel_w*e._body_mass_weights).sum(1)
        relative=self.foot_centers()-com[:,None]
        return torch.cat(((sole_heights(e)/.03).clamp(-1,3),((d.root_pos_w[:,2]-e.scene.env_origins[:,2]-.3)/.1)[:,None],
            ((relative*heading[:,None]).sum(2)/.1).clamp(-3,3),((relative*lateral[:,None]).sum(2)/.15).clamp(-3,3),
            (v*heading).sum(1)[:,None],(v*lateral).sum(1)[:,None],self.target_share()[:,None],
            self.controller.left_share[:,None],(self.support_hold/.2).clamp(0,1)[:,None],self.controller.ff/7.5,
            (self.elapsed()/4)[:,None],self.controller.feedback[:,:1]/.06),1)

    def update_events(self):
        e=self.env;d=e.robot.data;loads,speed,h=self.state()
        self.qualified=loadshift_qualified(e._foot_contact,loads,speed,h,self.goal,self.total_weight,
            d.root_pos_w[:,2]-e.scene.env_origins[:,2],d.projected_gravity_b[:,2],d.root_lin_vel_w[:,2],d.root_ang_vel_b.norm(dim=1),e._physical_fall_mask)
        self.qualified&=self.elapsed()>=1.
        self.support_hold=torch.where(self.qualified,self.support_hold+e.step_dt,torch.zeros_like(self.support_hold))
        self.success.copy_(self.support_hold>=.2-1e-6);self.just_success.copy_(self.success)
        self.step_completed.zero_();self.valid.zero_();self.pending.zero_()

    def reward(self,common,normal_forces):
        e=self.env;d=e.robot.data;loads,speed,h=self.state();index=self.goal[:,None]
        share=loads.gather(1,index)[:,0]/loads.sum(1).clamp(min=1)
        safe=(-common[2][:,2]>math.cos(math.radians(25)))&(common[3]>.28)&~e._physical_fall_mask
        bearing=(loads.sum(1)>=.8*self.total_weight)&e._foot_contact.any(1)
        target=self.target_share()
        tracking=torch.exp(-((share-target)/.15).square())*safe*bearing
        com=(d.body_com_pos_w*e._body_mass_weights).sum(1)
        feet=self.foot_centers();desired=(feet*torch.stack((torch.where(self.goal==0,target,1-target),torch.where(self.goal==1,target,1-target)),1)[:,:,None]).sum(1)
        # Match COM displacement to load allocation, allowing foot-edge contact.
        alignment=.4*torch.exp(-((com[:,:2]-desired[:,:2])/.06).square().sum(1))*safe*bearing
        progress=((share-.5)/.35).clamp(0,1)*safe*bearing*(speed.gather(1,index)[:,0]<.03)
        self.load_progress=(progress-self.best_load).clamp(min=0);self.best_load=torch.maximum(self.best_load,progress)
        penalties={'flat_orientation':common[2][:,:2].square().sum(1),
            'angular_velocity':.05*common[1].square().sum(1),'vertical_velocity':d.root_lin_vel_w[:,2].square(),
            'height':5*(common[3]-.315).square(),'feet_slide':2*(speed*e._foot_contact).sum(1),
            'action_rate':.01*(e.raw_actions-e.previous_raw_actions).square().sum(1),
            'joint_velocity':.0005*common[9].square().sum(1),'time_cost':torch.full_like(share,.05)}
        value=(tracking+alignment-sum(penalties.values()))*e.step_dt+self.load_progress+4*self.success.float()-2*e._physical_fall_mask.float()-.5*(e.reset_time_outs&~self.success).float()
        e.extras['log']={**{'Penalty/'+k:v.mean() for k,v in penalties.items()},'Reward/load_tracking':tracking.mean(),
            'Reward/com_alignment':alignment.mean(),'LoadShift/target_share':target.mean(),'LoadShift/support_share':share.mean(),
            'LoadShift/best_progress':self.load_progress.mean(),'LoadShift/hold_s':self.support_hold.mean(),
            'LoadShift/success_event':self.success.float().mean(),'LoadShift/qualified_fraction':self.qualified.float().mean(),
            'LoadShift/gravity_ff_abs_nm':self.controller.ff.abs().mean(),'LoadShift/roll_feedback_deg':torch.rad2deg(self.controller.feedback.abs()).mean(),
            'LoadShift/action_clip_fraction':(e.raw_actions.abs()>=.999).float().mean()}
        if hasattr(e,'_eval_snapshot'):
            e._eval_snapshot.update(loadshift_goal=self.goal.clone(),loadshift_target_share=target.clone(),loadshift_support_share=share.clone(),
                loadshift_hold_s=self.support_hold.clone(),loadshift_qualified=self.qualified.clone(),loadshift_success_event=self.success.clone(),
                loadshift_ff_abs_nm=self.controller.ff.abs().mean(1))
        return value
