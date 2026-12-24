"""v29 reward-only recentering: non-saturating line cost and inward velocity goal."""
import torch
from humanoid_robust_walk_task import RobustLineWalkTask

SETTINGS={'target_forward_m_s':.12,'offset_scale_m':.10,'offset_weight':.8,
 'inward_gain_per_s':.4,'max_inward_speed_m_s':.03,'lateral_tracking_scale_m_s':.04,
 'lateral_tracking_weight':1.,'heading_tracking_scale_rad':.20,'heading_tracking_weight':.75,
 'offset_observation_limit_m':3.,'observation_space':72,'external_support':False,
 'motor_feedback_changed':False,'horizons_s':[30.,60.,120.]}

def smooth_l1(value):
    magnitude=value.abs()
    return torch.where(magnitude<=1,.5*value.square(),magnitude-.5)

def recenter_terms(offset,yaw,lateral_velocity):
    """All costs are nonnegative rates; the reference points inward, never backward."""
    desired_vy=(-.4*offset).clamp(-.03,.03)
    desired_yaw=torch.atan2(desired_vy,torch.full_like(desired_vy,.12))
    error=yaw-desired_yaw;error=torch.atan2(torch.sin(error),torch.cos(error))
    costs={'offset':.8*smooth_l1(offset/.10),
      'lateral_velocity':smooth_l1((lateral_velocity-desired_vy)/.04),
      'heading':.75*smooth_l1(error/.20)}
    return costs,desired_vy,desired_yaw,error

def replaced_costs(offset,yaw,lateral_velocity):
    # Exactly the two inherited capped line-offset costs, the lateral speed
    # cost, and LineWalkTask's heading cost. Preserve the mild original cosine
    # heading cost, forward reward, slip cost and loaded-step event bonuses.
    return (.5*(offset/.3).square().clamp(max=4)
        +.5*(offset/.15).square().clamp(max=4)
        +2*(lateral_velocity/.15).square().clamp(max=4)
        +.5*(yaw/.25).square().clamp(max=4))

class RecenterWalkTask(RobustLineWalkTask):
    def observation_features(self):
        features=super().observation_features()
        offset,_=self.line_state()
        # Preserve the v27 input through +/-0.9m; retain distance information
        # farther away instead of saturating at that point.
        features[:,-3]=(offset/.3).clamp(-10,10)
        return features

    def reward(self,common,normal_forces):
        value=super().reward(common,normal_forces);e=self.env
        offset,yaw=self.line_state();h=e._episode_heading
        lateral=torch.stack((-h[:,1],h[:,0],torch.zeros_like(h[:,0])),1)
        vy=(e.robot.data.root_lin_vel_w*lateral).sum(1)
        costs,reference_vy,reference_yaw,error=recenter_terms(offset,yaw,vy)
        value+=(replaced_costs(offset,yaw,vy)-sum(costs.values()))*e.step_dt
        e.extras['log'].update({'LinePenalty/offset':costs['offset'].mean(),'LinePenalty/heading':costs['heading'].mean(),
            'Straight/lateral_velocity':-costs['lateral_velocity'].mean(),'Straight/lateral_offset':torch.zeros((),device=e.device),
            'Recenter/reference_vy_m_s':reference_vy.mean(),'Recenter/abs_yaw_tracking_error_deg':torch.rad2deg(error).abs().mean()})
        if hasattr(e,'_eval_snapshot'):
            e._eval_snapshot.update(recenter_reference_vy_m_s=reference_vy.clone(),recenter_reference_yaw_rad=reference_yaw.clone(),recenter_yaw_error_rad=error.clone())
        return value
