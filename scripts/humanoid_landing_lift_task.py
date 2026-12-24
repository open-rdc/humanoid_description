"""Second-step lift task: no progress credit for grounded dragging.

Keeps v10 reset mechanics and landing success tests, with bounded load-transfer
credit, supported swing rewards and contact-independent foot-slip weighting.
"""
import math
import torch
from humanoid_landing_task import LandingTask, SETTINGS as BASE_SETTINGS
from humanoid_g1_rewards import g1_walking_terms, WEIGHTS as BASE_WEIGHTS
from humanoid_g1_progress_rewards import normalized_velocity_tracking

SETTINGS = {**BASE_SETTINGS, 'success_bonus': 4., 'touchdown_bonus': 1.,
            'liftoff_bonus': .4, 'unloading_bonus': .3,
            'swing_reward_budget_s': .25, 'credit_clearance_m': .008,
            'support_weight_fraction_min': .4}
WEIGHTS = {k: BASE_WEIGHTS[k] for k in (
    'base_linear_velocity', 'base_angular_velocity', 'joint_vel', 'joint_acc',
    'dof_pos_limits', 'energy', 'base_height', 'undesired_contacts')}
WEIGHTS.update(goal_lift=1.5, goal_forward_swing=1.5, track_lin_vel_xy=.05,
               forward_progress=.15, action_rate=.02, flat_orientation=2.,
               joint_deviation_legs=.1, feet_slide=3., goal_drag=2.,
               long_goal_air=1., time_cost=.1)
EVENT_WEIGHTS = {k: SETTINGS[k] for k in (
    'success_bonus', 'touchdown_bonus', 'liftoff_bonus', 'unloading_bonus',
    'failure_cost', 'timeout_cost')}


def lift_shaping_terms(contact, sole_height, sole_velocity, normal_forces, goal,
                       safe, relative_advance, air_time, credited_air, velocity,
                       forward_speed, total_weight):
    """Pure tensor rates and bounded unloading potential, symmetric in side."""
    index = goal[:, None]
    own = contact.gather(1, index)[:, 0]
    other = contact.gather(1, 1-index)[:, 0]
    height = sole_height.gather(1, index)[:, 0]
    forces = normal_forces.clamp(min=0) * contact
    other_force = forces.gather(1, 1-index)[:, 0]
    own_force = forces.gather(1, index)[:, 0]
    supported = other & safe & (other_force >= .4 * total_weight)
    support = (other_force / (.8 * total_weight)).clamp(0, 1) * supported
    airborne = ~own & supported
    clear = height >= .008
    budget = (1-credited_air/.25).clamp(0, 1)
    # Never reward a toe/heel height while that same foot remains in contact.
    lift = (height/.01).clamp(0, 1) * torch.exp(-((height-.03).clamp(min=0)/.02).square())
    relative = relative_advance.gather(1, index)[:, 0]
    gate = airborne * clear * budget
    rates = {
        'goal_lift': 1.5 * lift * airborne * support * budget,
        'goal_forward_swing': 1.5 * (relative/.03).clamp(0, 1) * gate * support,
        'track_lin_vel_xy': .05 * normalized_velocity_tracking(velocity, .2) * gate,
        'forward_progress': .15 * (forward_speed/.2).clamp(-1, 1) * gate,
    }
    speed = sole_velocity[:, :, :2].norm(dim=-1)
    # Equal per-contact weighting: low load cannot hide dragging a foot.
    penalties = {
        'feet_slide': 3. * (speed*contact).sum(1),
        'goal_drag': 2. * speed.gather(1,index)[:,0] * own,
        'long_goal_air': ((air_time-.3).clamp(min=0)/.3).square(),
        'time_cost': torch.full_like(height, .1),
    }
    unloading = (other_force / (own_force+other_force).clamp(min=1)) * supported
    return rates, penalties, unloading, airborne & clear


def sole_heights(env):
    from isaaclab.utils.math import quat_apply
    data = env.robot.data
    points = env._g1_sole_support_vertices
    count = points.shape[1]
    quat = data.body_link_quat_w[:,env._feet_ids,None,:].expand(-1,-1,count,-1)
    local = points[None].expand(env.num_envs,-1,-1,-1)
    rotated = quat_apply(quat.reshape(-1,4),local.reshape(-1,3)).reshape(env.num_envs,2,count,3)
    return (data.body_link_pos_w[:,env._feet_ids,2] + rotated[:,:,:,2].amin(2)
            - env.scene.env_origins[:,None,2])


class LandingLiftTask(LandingTask):
    def __init__(self, env, path, usd_path):
        super().__init__(env, path, usd_path)
        self.total_weight = float(env.robot.root_physx_view.get_masses()[0].sum()) * 9.81
        self.unloading_best = torch.zeros(env.num_envs, device=env.device)
        self.credited_air = torch.zeros_like(self.unloading_best)
        self.bank_forces = torch.tensor([s['normal_forces_n'] for s in self.bank['states']],
                                       device=env.device)

    def reset(self, env_ids, state_indices=None):
        super().reset(env_ids, state_indices)
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        loads = self.bank_forces[self.indices[ids]].clamp(min=0)
        self.unloading_best[ids] = loads.gather(1,1-self.goal[ids,None])[:,0] / loads.sum(1).clamp(min=1)
        self.credited_air[ids] = 0

    def observation_features(self):
        e = self.env
        h = sole_heights(e)
        height = e.robot.data.root_pos_w[:,2] - e.scene.env_origins[:,2]
        return torch.cat(((h/.03).clamp(-1,3),
                          (e._foot_air_time/.3).clamp(0,3),
                          (e._foot_forward_advance/.1).clamp(-3,3),
                          ((height-.3)/.1)[:,None].clamp(-3,3),
                          (e.episode_length_buf.float()*e.step_dt/2)[:,None]),1)

    def reward(self, common, normal_forces):
        e = self.env
        (velocity, angular, gravity, height, contact, sole_height, sole_velocity,
         phase, q, dq, ddq, torque, action_delta, limits, roll_deviation,
         undesired, terminated, target_height, target_speed, stance_fraction, clearance) = common
        _, penalties = g1_walking_terms(*common)
        safe = (-gravity[:,2] > math.cos(math.radians(25))) & (height > .26) & ~e._physical_fall_mask
        air = e._foot_air_time.gather(1,self.goal[:,None])[:,0]
        rates, extra, unloading, qualified_air = lift_shaping_terms(
            contact, sole_height, sole_velocity, normal_forces, self.goal, safe,
            e._foot_forward_advance-e._body_forward_advance, air, self.credited_air,
            velocity, e._forward_displacement/e.step_dt, self.total_weight)
        penalties.update(extra)
        penalties['action_rate'] = .02*action_delta.square().sum(1)
        penalties['flat_orientation'] = 2*gravity[:,:2].square().sum(1)
        penalties['joint_deviation_legs'] = .1*roll_deviation.abs().sum(1)
        # Improvement only, once per episode: holding an unloaded foot earns no stream.
        unload_delta = (unloading-self.unloading_best).clamp(min=0)
        self.unloading_best = torch.maximum(self.unloading_best, unloading)
        self.credited_air += qualified_air.float()*e.step_dt
        h = sole_height.gather(1,self.goal[:,None])[:,0]
        new_air = qualified_air & (air >= .05-1e-6) & ~self.air_paid
        self.air_paid |= new_air
        new_touch = self.valid & ~self.touch_paid
        self.touch_paid |= self.valid
        event = (4*self.just_success.float() + new_touch.float() + .4*new_air.float()
                 + .3*unload_delta - e._physical_fall_mask.float()
                 - .5*(e.reset_time_outs & ~self.success).float())
        e.extras['log'] = {
            **{f'Reward/{k}': v.mean() for k,v in rates.items()},
            **{f'Penalty/{k}': v.mean() for k,v in penalties.items()},
            'Landing/success_event': self.just_success.float().mean(),
            'Landing/forward_touchdown_event': new_touch.float().mean(),
            'Landing/liftoff_event': new_air.float().mean(),
            'Landing/unloading_improvement': unload_delta.mean(),
            'Landing/qualified_air_fraction': qualified_air.float().mean(),
            'Landing/goal_air_s': air.mean(), 'Landing/goal_height_m': h.mean(),
            'Landing/goal_right_fraction': self.goal.float().mean(),
            'Landing/physical_failure': e._physical_fall_mask.float().mean(),
            'Landing/tilt_deg': torch.rad2deg(torch.acos((-gravity[:,2]).clamp(-1,1))).mean(),
        }
        if hasattr(e, '_eval_snapshot'):
            e._eval_snapshot.update(landing_success_event=self.just_success.clone(),
                landing_goal_side=self.goal.clone(), valid_forward_landing_count=new_touch.float(),
                clearance_reward_rate=rates['goal_lift'].clone(),
                qualified_goal_air=qualified_air.clone(), liftoff_event=new_air.clone())
        return (sum(rates.values())-sum(penalties.values()))*e.step_dt + event
