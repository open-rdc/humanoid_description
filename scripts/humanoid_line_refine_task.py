"""v31: modest line-cost refinement on the frozen v30 pace reward."""
import torch
from humanoid_pace_walk_task import PaceWalkTask, damped_recenter_terms

SETTINGS = {
    'offset_cost_multiplier': 1.25,
    'lateral_velocity_cost_multiplier': 1.10,
    'heading_cost_multiplier': 1.10,
    'target_forward_m_s': 0.12,
    'reference_targets_changed': False,
    'motor_feedback_changed': False,
    'external_support': False,
    'base_variant': 'g1_walk_v30_pace_plusx',
}

def refinement_costs(offset, yaw, com_vy):
    base, *_ = damped_recenter_terms(offset, yaw, com_vy)
    return {key: base[key] * (SETTINGS[key + '_cost_multiplier'] - 1.)
            for key in base}

class LineRefineWalkTask(PaceWalkTask):
    def reward(self, common, normal_forces):
        value = super().reward(common, normal_forces)
        e = self.env
        h = e._episode_heading
        lateral = torch.stack((-h[:, 1], h[:, 0], torch.zeros_like(h[:, 0])), 1)
        com_velocity = (e.robot.data.body_com_lin_vel_w * e._body_mass_weights).sum(1)
        com_vy = (com_velocity * lateral).sum(1)
        offset, yaw = self.line_state()
        extra = refinement_costs(offset, yaw, com_vy)
        value -= sum(extra.values()) * e.step_dt
        e.extras['log'].update({'LineRefine/extra_' + key: cost.mean()
                               for key, cost in extra.items()})
        return value
