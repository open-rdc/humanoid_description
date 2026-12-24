"""Progress walking with exact sole geometry and load-aware anti-sliding credit.

The environment supplies true convex-support minimum heights. Mechanical model,
termination conditions, control amplitudes and actuator settings are unchanged.
"""
import torch
from humanoid_g1_progress_rewards import g1_progress_terms, WEIGHTS as PROGRESS_WEIGHTS, EVENT_WEIGHTS, REFERENCE_COMMIT

WEIGHTS = {**PROGRESS_WEIGHTS, 'feet_slide': 1.0, 'feet_clearance': 4.0, 'swing_forward': 2.0}
EVENT_WEIGHTS = {'alternating_forward_touchdown': 0.3}
CONTACT_SETTINGS = {'slip_std_m_s': 0.10, 'support_force_ramp_n': 10.0,
                    'sole_height_geometry': 'convex_hull_support_vertices',
                    'double_support_progress_floor': 0.15, 'swing_forward_target_m': 0.02}


def loaded_support_quality(contact, sole_velocity, normal_forces, slip_std=0.05, force_ramp=10.0):
    pressure = normal_forces.clamp(min=0) * contact
    total = pressure.sum(dim=1)
    slip = (sole_velocity[:,:,:2].norm(dim=-1) * pressure).sum(dim=1) / total.clamp(min=1.0)
    load_gate = (total / force_ramp).clamp(0,1)
    quality = torch.exp(-(slip/slip_std).square()) * load_gate
    return slip, quality, load_gate


def g1_stride_terms(velocity, angular_velocity, gravity, height, contact,
                     sole_height, sole_velocity, phase, joint_pos, joint_vel,
                     joint_acc, applied_torque, action_delta, soft_limits,
                     hip_roll_deviation, undesired_contacts, terminated,
                     target_height, target_speed=0.2, stance_fraction=0.55,
                     clearance=0.01, *, normal_forces, measured_forward_speed,
                     alternating_touchdown, touchdown_air_time,
                     foot_advance, body_advance, foot_lead):
    rewards, penalties, events = g1_progress_terms(
        velocity, angular_velocity, gravity, height, contact, sole_height,
        sole_velocity, phase, joint_pos, joint_vel, joint_acc, applied_torque,
        action_delta, soft_limits, hip_roll_deviation, undesired_contacts,
        terminated, target_height, target_speed, stance_fraction, clearance,
        measured_forward_speed=measured_forward_speed,
        alternating_touchdown=alternating_touchdown,
        touchdown_air_time=touchdown_air_time, foot_advance=foot_advance,
        body_advance=body_advance, foot_lead=foot_lead)
    slip, quality, load_gate = loaded_support_quality(contact, sole_velocity, normal_forces, slip_std=0.10)
    phases = torch.stack((phase, (phase + .5).remainder(1.0)), dim=1)
    scheduled = phases >= stance_fraction
    supported = scheduled & contact.flip(dims=(1,))
    safe = ((-gravity[:,2] > 0.819152) & (height >= target_height-.06) & ~terminated)
    lift = (sole_height / clearance).clamp(0,1)
    # Gradual lift credit exists before the contact threshold is crossed.
    lift_score = (lift * supported).sum(dim=1) * safe * load_gate
    # Translation of the whole robot does not count as swinging a foot forward.
    relative_advance = ((foot_advance-body_advance) / .02).clamp(0,1)
    swing_score = (relative_advance * lift * supported * ~contact).sum(dim=1) * safe * load_gate
    walking_gate = .15 + .85 * lift_score.clamp(0,1)
    for key in ('track_lin_vel_xy', 'forward_progress'):
        value = rewards[key]
        # Backward/poor-tracking costs remain: slipping cannot hide negative credit.
        rewards[key] = torch.where(value > 0, value * quality * walking_gate, value)
    rewards['feet_clearance'] = WEIGHTS['feet_clearance'] * lift_score
    rewards['swing_forward'] = WEIGHTS['swing_forward'] * swing_score
    events['alternating_forward_touchdown'] *= 3.0
    penalties['feet_slide'] = WEIGHTS['feet_slide'] * slip
    diagnostics = {'loaded_support_slip_m_s': slip, 'support_quality': quality, 'walking_gate': walking_gate,
                   'supported_lift': lift_score, 'forward_swing': swing_score}
    return rewards, penalties, events, diagnostics
