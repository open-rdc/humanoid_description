"""Keep commanded pace, lateral corridor and loaded-body height through two steps."""
import math
import torch
from humanoid_load_transfer_task import LoadTransferTask,SETTINGS as TRANSFER_SETTINGS,WEIGHTS as TRANSFER_WEIGHTS,EVENT_WEIGHTS as TRANSFER_EVENTS,initialize_transfer_actor,MATERIAL
from humanoid_forward_walk_task import body_progress_rates,forward_step_quality
from humanoid_grip_task import contact_point_velocity
from humanoid_g1_progress_rewards import normalized_velocity_tracking

SETTINGS={**TRANSFER_SETTINGS,'target_forward_velocity':.05,'forward_overspeed_start_m_s':.08,
    'lateral_speed_start_m_s':.15,'lateral_corridor_half_width_m':.10,
    'loaded_waist_height_floor_m':.29,'two_step_supported_bonus':2.,
    'two_step_supported_min_height_m':.28,'two_step_supported_max_tilt_deg':20.,
    'stance_knee_guard_enabled':False,'episode_success_terminates':False}
WEIGHTS={**TRANSFER_WEIGHTS,'track_lin_vel_xy':.8,'forward_progress':.8,
    'forward_overspeed':.4,'lateral_speed':.6,'lateral_corridor':.5,
    'support_height':.6,'support_descent':.2}
EVENT_WEIGHTS={**TRANSFER_EVENTS,'two_step_supported_bonus':2.}


def steady_motion_terms(velocity,body_speed,support_forward,support_speed,other_load,
                        lateral_offset,height,bearing,safe,total_weight):
    support=(other_load/(.8*total_weight)).clamp(0,1)*(other_load>=.4*total_weight)*safe
    slip_gate=torch.exp(-(support_speed/.06).square())
    # The old reward kept increasing until 2x commanded speed. Cap at the command.
    useful=(body_speed-support_forward.clamp(min=0)).clamp(min=0)
    forward=(useful/.05).clamp(max=1)*support*slip_gate
    backward=(-body_speed/.05).clamp(0,2)*safe
    rewards={'forward_progress':.8*(forward-backward),
             'track_lin_vel_xy':.8*normalized_velocity_tracking(velocity,.05,sigma=.05)*support*slip_gate}
    penalties={'forward_overspeed':.4*((velocity[:,0]-.08).clamp(min=0)/.08).square().clamp(max=4)*bearing,
       'lateral_speed':.6*((velocity[:,1].abs()-.15).clamp(min=0)/.15).square().clamp(max=4)*bearing,
       'lateral_corridor':.5*((lateral_offset.abs()-.10).clamp(min=0)/.08).square().clamp(max=4)*bearing,
       'support_height':.6*((.29-height).clamp(min=0)/.04).square().clamp(max=4)*bearing,
       'support_descent':.2*((-velocity[:,2]).clamp(min=0)/.15).square().clamp(max=4)*bearing}
    corridor=torch.exp(-((lateral_offset.abs()-.10).clamp(min=0)/.08).square())
    return rewards,penalties,corridor


def supported_two_step_event(steps,forward_steps,retained,height,gravity_z,already):
    return ((steps>=2)&(forward_steps>=2)&retained&(height>=.28)
        &(-gravity_z>math.cos(math.radians(20)))&~already)


def initialize_steady_actor(runner,checkpoint,model_usd):
    return initialize_transfer_actor(runner,checkpoint,model_usd,allowed_profiles=('transfer','steady'))


class SteadySupportTask(LoadTransferTask):
    def __init__(self,env,path,usd_path):
        super().__init__(env,path,usd_path)
        self.two_step_supported=torch.zeros(env.num_envs,device=env.device,dtype=torch.bool)

    def reset(self,env_ids,state_indices=None):
        super().reset(env_ids,state_indices)
        self.two_step_supported[env_ids]=False

    def reward(self,common,normal_forces):
        e=self.env;d=e.robot.data;goal=self.goal.clone();index=goal[:,None];other=1-index
        heading=e._episode_heading
        lateral=torch.stack((-heading[:,1],heading[:,0],torch.zeros(e.num_envs,device=e.device)),1)
        velocity=torch.stack(((d.root_lin_vel_w*heading).sum(1),(d.root_lin_vel_w*lateral).sum(1),d.root_lin_vel_w[:,2]),1)
        lateral_offset=((d.root_pos_w-e._episode_start_pos)*lateral).sum(1)
        point=torch.stack([s.data.contact_pos_w[:,0,0,:] for s in e._foot_sensors],1)
        feet_velocity,_=contact_point_velocity(d.body_link_pos_w[:,e._feet_ids],d.body_link_lin_vel_w[:,e._feet_ids],d.body_link_ang_vel_w[:,e._feet_ids],point)
        support_speed=feet_velocity[:,:,:2].norm(dim=-1).gather(1,other)[:,0]
        other_contact=e._foot_contact.gather(1,other)[:,0]
        support_forward=(feet_velocity*heading[:,None]).sum(2).gather(1,other)[:,0]*other_contact
        load=normal_forces.gather(1,other)[:,0]*other_contact
        safe=(-common[2][:,2]>math.cos(math.radians(25)))&(common[3]>.26)&~e._physical_fall_mask
        bearing=(normal_forces.sum(1)>=.5*self.total_weight)&~e._physical_fall_mask
        body_speed=e._forward_displacement/e.step_dt
        old_rates=body_progress_rates(body_speed,support_forward,support_speed,load,common[0],safe,self.total_weight)
        rates,penalties,corridor=steady_motion_terms(velocity,body_speed,support_forward,support_speed,load,lateral_offset,common[3],bearing,safe,self.total_weight)
        # Discount forward-step credit outside the corridor, retaining backward costs.
        event=self.step_completed.clone()
        advance=((d.root_pos_w-self.step_origin)*heading).sum(1)
        slip_at_event=self.support_slip+support_speed*other_contact*e.step_dt
        old_quality,_=forward_step_quality(advance,slip_at_event,self.supported_air)
        tiers=(self.forward_steps+1).clamp(max=3).float()
        discount=tiers*old_quality.clamp(min=0)*event*(1-corridor)
        was_paid=self.retention_paid.clone();old_stance=self.stance_side.clone();previous_forward=self.forward_steps.clone()
        value=super().reward(common,normal_forces)
        forward_event=self.forward_steps>previous_forward
        discount+=.75*forward_event*(self.forward_steps==2)*(1-corridor)
        retained=self.retention_paid&~was_paid&(self.stance_side==old_stance)
        two_step=supported_two_step_event(self.completed_steps,self.forward_steps,retained,common[3],common[2][:,2],self.two_step_supported)
        self.two_step_supported|=two_step
        value+=(sum(rates.values())-sum(old_rates.values())-sum(penalties.values()))*e.step_dt-discount+2.*two_step.float()
        for k,v in rates.items():e.extras['log']['Reward/'+k]=v.mean()
        for k,v in penalties.items():e.extras['log']['Penalty/'+k]=v.mean()
        e.extras['log'].update({'Support/two_step_retained_event':two_step.float().mean(),
            'Support/two_step_retained_fraction':self.two_step_supported.float().mean(),
            'Motion/lateral_offset_m':lateral_offset.abs().mean(),'Motion/lateral_speed_m_s':velocity[:,1].abs().mean(),
            'Motion/forward_speed_m_s':velocity[:,0].mean(),'Motion/corridor_step_discount':discount.mean()})
        if hasattr(e,'_eval_snapshot'):
            e._eval_snapshot.update(two_step_retained_event=two_step.clone(),two_step_retained=self.two_step_supported.clone(),
                lateral_offset_m=lateral_offset.clone(),lateral_speed_m_s=velocity[:,1].clone(),vertical_speed_m_s=velocity[:,2].clone())
        return value
