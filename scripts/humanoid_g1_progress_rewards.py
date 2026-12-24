"""Progress-oriented walking trial, separate from the reproducible G1 baseline.

All continuous terms are rates. Valid forward alternating touchdown receives a
one-time event reward (not multiplied by dt). No model or actuator edits.
"""
import math
import torch
from humanoid_g1_rewards import g1_walking_terms, WEIGHTS as BASE_WEIGHTS, REFERENCE_COMMIT

WEIGHTS = {**BASE_WEIGHTS, 'track_lin_vel_xy': 3.0, 'forward_progress': 1.5,
           'joint_deviation_legs': 0.2, 'alive': 0.05}
WEIGHTS.pop('gait')
EVENT_WEIGHTS = {'alternating_forward_touchdown': 0.1}


def normalized_velocity_tracking(velocity, target_speed, sigma=0.15):
    if target_speed <= 0 or sigma <= 0:
        raise ValueError('Positive forward command and sigma required')
    baseline = math.exp(-(target_speed / sigma) ** 2)
    error = (velocity[:, 0] - target_speed).square() + velocity[:, 1].square()
    score = (torch.exp(-error / sigma**2) - baseline) / (1 - baseline)
    return score.clamp(-1, 1)


def g1_progress_terms(velocity, angular_velocity, gravity, height, contact,
                      sole_height, sole_velocity, phase, joint_pos, joint_vel,
                      joint_acc, applied_torque, action_delta, soft_limits,
                      hip_roll_deviation, undesired_contacts, terminated,
                      target_height, target_speed=0.2, stance_fraction=0.55,
                      clearance=0.01, *, measured_forward_speed,
                      alternating_touchdown, touchdown_air_time,
                      foot_advance, body_advance, foot_lead):
    rewards, penalties = g1_walking_terms(
        velocity, angular_velocity, gravity, height, contact, sole_height,
        sole_velocity, phase, joint_pos, joint_vel, joint_acc, applied_torque,
        action_delta, soft_limits, hip_roll_deviation, undesired_contacts,
        terminated, target_height, target_speed, stance_fraction, clearance)
    safe = ((-gravity[:, 2] > math.cos(math.radians(35)))
            & (height >= target_height - 0.06) & contact.any(dim=1) & ~terminated)
    tracking = normalized_velocity_tracking(velocity, target_speed)
    rewards['track_lin_vel_xy'] = WEIGHTS['track_lin_vel_xy'] * torch.where(
        tracking > 0, tracking * safe, tracking)
    progress = (measured_forward_speed / target_speed).clamp(-1, 1)
    rewards['forward_progress'] = WEIGHTS['forward_progress'] * torch.where(
        progress > 0, progress * safe, progress)
    rewards['alive'] = WEIGHTS['alive'] * (~terminated).float()
    # Remove the contact-matching bonus that pays even when both feet stay down.
    rewards.pop('gait')
    phases = torch.stack((phase, (phase + .5).remainder(1.0)), dim=1)
    supported_swing = (phases >= stance_fraction) & contact.flip(dims=(1,))
    # Smooth credit starts at millimetres of actual lift, without a binary
    # own-foot contact gate. The other leg must still be supporting the body.
    lift = (sole_height / clearance).clamp(0, 1)
    rewards['feet_clearance'] = WEIGHTS['feet_clearance'] * (lift * supported_swing).sum(dim=1) * safe
    penalties['joint_deviation_legs'] = WEIGHTS['joint_deviation_legs'] * hip_roll_deviation.abs().sum(dim=1)
    valid = (alternating_touchdown & (touchdown_air_time >= .05)
             & (foot_advance >= .02) & (body_advance >= .005)
             & (foot_lead >= .005) & contact & contact.flip(dims=(1,))
             & safe.unsqueeze(1))
    events = {'alternating_forward_touchdown':
              EVENT_WEIGHTS['alternating_forward_touchdown'] * valid.float().sum(dim=1)}
    return rewards, penalties, events
