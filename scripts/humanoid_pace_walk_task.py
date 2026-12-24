"""v30:COM speed tracking and damped line-recovery reward targets;v29 mechanics."""
import torch
from humanoid_recenter_walk_task import RecenterWalkTask,recenter_terms,smooth_l1
from humanoid_straight_walk_task import directional_terms

SETTINGS={'target_forward_m_s':.12,'com_speed_tracking_weight':4.,'com_speed_tracking_width_m_s':.04,
 'overspeed_grace_m_s':.02,'overspeed_scale_m_s':.04,'loaded_step_bonus_scale':.5,
 'inward_gain_per_s':.30,'lateral_velocity_damping':.5,'max_inward_speed_m_s':.025,
 'velocity_source':'whole_body_COM_existing_policy_observation','observation_space':72,
 'external_support':False,'motor_feedback_changed':False,'horizons_s':[30.,60.,120.]}

def pace_rates(com_vx,safe,bearing):
    moving=(com_vx/.04).clamp(0,1)
    reward=4*torch.exp(-((com_vx-.12)/.04).square())*moving*(safe&bearing)
    overspeed=smooth_l1(((com_vx-.14)/.04).clamp(min=0))
    return reward,overspeed

def damped_recenter_terms(offset,yaw,com_vy):
    reference_vy=(-.30*offset-.5*com_vy).clamp(-.025,.025)
    reference_yaw=torch.atan2(reference_vy,torch.full_like(reference_vy,.12))
    error=yaw-reference_yaw;error=torch.atan2(torch.sin(error),torch.cos(error))
    costs={'offset':.8*smooth_l1(offset/.10),
      'lateral_velocity':smooth_l1((com_vy-reference_vy)/.04),
      'heading':.75*smooth_l1(error/.20)}
    return costs,reference_vy,reference_yaw,error

def loaded_bonus_adjustment(event,count):
    # Event rewards are discrete,not multiplied by control dt.
    return -.5*event.float()*count.float().clamp(max=2)

class PaceWalkTask(RecenterWalkTask):
    def reward(self,common,normal_forces):
        value=super().reward(common,normal_forces);e=self.env;d=e.robot.data;h=e._episode_heading
        lateral=torch.stack((-h[:,1],h[:,0],torch.zeros_like(h[:,0])),1)
        root_vx=(d.root_lin_vel_w*h).sum(1);root_vy=(d.root_lin_vel_w*lateral).sum(1)
        com_velocity=(d.body_com_lin_vel_w*e._body_mass_weights).sum(1)
        com_vx=(com_velocity*h).sum(1);com_vy=(com_velocity*lateral).sum(1)
        offset,yaw=self.line_state();loads,_,_=self.state()
        safe=(-common[2][:,2]>.9063078)&(common[3]>.26)&~e._physical_fall_mask
        bearing=loads.sum(1)>=.7*self.total_weight
        old_direction=directional_terms(root_vx,root_vy,offset,torch.cos(yaw),safe,bearing,self.elapsed())
        speed_reward,overspeed=pace_rates(com_vx,safe,bearing)
        old_costs,*_=recenter_terms(offset,yaw,root_vy)
        costs,reference_vy,reference_yaw,error=damped_recenter_terms(offset,yaw,com_vy)
        value+=(speed_reward-overspeed-old_direction['forward']-old_direction['velocity_tracking']+sum(old_costs.values())-sum(costs.values()))*e.step_dt
        value+=loaded_bonus_adjustment(self.loaded_step_event,self.step_count)
        e.extras['log'].update({'Reward/forward_progress':speed_reward.mean(),
          'Straight/forward_progress':speed_reward.mean(),'Straight/velocity_tracking':torch.zeros((),device=e.device),
          'Straight/lateral_velocity':-costs['lateral_velocity'].mean(),
          'LinePenalty/offset':costs['offset'].mean(),'LinePenalty/heading':costs['heading'].mean(),
          'Recenter/reference_vy_m_s':reference_vy.mean(),'Recenter/abs_yaw_tracking_error_deg':torch.rad2deg(error).abs().mean(),
          'Pace/com_forward_velocity_m_s':com_vx.mean(),'Pace/abs_speed_error_m_s':(com_vx-.12).abs().mean(),
          'Pace/com_lateral_velocity_m_s':com_vy.mean(),'Pace/overspeed_cost':overspeed.mean()})
        if hasattr(e,'_eval_snapshot'):
            e._eval_snapshot.update(pace_com_forward_m_s=com_vx.clone(),pace_com_lateral_m_s=com_vy.clone(),
                pace_reference_vy_m_s=reference_vy.clone(),pace_reference_yaw_rad=reference_yaw.clone(),pace_speed_error_m_s=(com_vx-.12).clone())
        return value
