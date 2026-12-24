"""Progress walking with exact sole geometry and load-aware anti-sliding credit.

The environment supplies true convex-support minimum heights. Mechanical model,
termination conditions, control amplitudes and actuator settings are unchanged.
"""
import torch
from humanoid_g1_progress_rewards import g1_progress_terms, WEIGHTS as PROGRESS_WEIGHTS, EVENT_WEIGHTS, REFERENCE_COMMIT

WEIGHTS = {**PROGRESS_WEIGHTS, 'feet_slide': 2.0}
CONTACT_SETTINGS = {'slip_std_m_s': 0.05, 'support_force_ramp_n': 10.0,
                    'sole_height_geometry': 'convex_hull_support_vertices'}


def loaded_support_quality(contact, sole_velocity, normal_forces, slip_std=0.05, force_ramp=10.0):
    pressure = normal_forces.clamp(min=0) * contact
    total = pressure.sum(dim=1)
    slip = (sole_velocity[:,:,:2].norm(dim=-1) * pressure).sum(dim=1) / total.clamp(min=1.0)
    load_gate = (total / force_ramp).clamp(0,1)
    quality = torch.exp(-(slip/slip_std).square()) * load_gate
    return slip, quality, load_gate


def g1_contact_terms(velocity, angular_velocity, gravity, height, contact,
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
    slip, quality, load_gate = loaded_support_quality(contact, sole_velocity, normal_forces)
    for key in ('track_lin_vel_xy', 'forward_progress'):
        value = rewards[key]
        # Backward/poor-tracking costs remain: slipping cannot hide negative credit.
        rewards[key] = torch.where(value > 0, value * quality, value)
    rewards['feet_clearance'] *= load_gate
    penalties['feet_slide'] = WEIGHTS['feet_slide'] * slip
    diagnostics = {'loaded_support_slip_m_s': slip, 'support_quality': quality}
    return rewards, penalties, events, diagnostics
