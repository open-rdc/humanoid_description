"""Bound swing height and reward forward landing followed by loaded support.

The environment supplies true convex-support minimum heights. Mechanical model,
termination conditions, control amplitudes and actuator settings are unchanged.
"""
import torch
from humanoid_g1_progress_rewards import g1_progress_terms, WEIGHTS as PROGRESS_WEIGHTS, EVENT_WEIGHTS, REFERENCE_COMMIT

WEIGHTS = {**PROGRESS_WEIGHTS, 'feet_slide': 1.0, 'feet_clearance': 1.5, 'swing_forward': 1.0,
           'lateral_velocity': 3.0, 'base_angular_velocity': 0.10, 'excess_clearance': 0.5,
           'unloading': 0.6, 'support_bias': 4.0, 'prolonged_air': 1.0, 'missed_swing': 2.0, 'missed_stance': 1.0}
EVENT_WEIGHTS = {'alternating_forward_touchdown': 0.6, 'stable_load_transfer': 0.4}
CONTACT_SETTINGS = {'slip_std_m_s': 0.10, 'support_force_ramp_n': 10.0,
                    'sole_height_geometry': 'convex_hull_support_vertices',
                    'double_support_progress_floor': 0.15, 'swing_forward_target_m': 0.02,
                    'max_rewarded_clearance_m': 0.03, 'clearance_falloff_m': 0.02,
                    'stable_transfer_time_s': 0.10, 'stable_transfer_min_load_n': 20.0,
                    'stable_transfer_max_slip_m_s': 0.05,
                    'support_history_time_s': 1.6, 'support_bias_warmup_s': 0.8,
                    'max_air_time_s': 0.45, 'first_valid_landing_reward': 0.1, 'swing_min_clearance_m': 0.008,
                    'policy_extra_observations': 'contact_LR, normal_load_LR_div_100N'}


def loaded_support_quality(contact, sole_velocity, normal_forces, slip_std=0.05, force_ramp=10.0):
    pressure = normal_forces.clamp(min=0) * contact
    total = pressure.sum(dim=1)
    slip = (sole_velocity[:,:,:2].norm(dim=-1) * pressure).sum(dim=1) / total.clamp(min=1.0)
    load_gate = (total / force_ramp).clamp(0,1)
    quality = torch.exp(-(slip/slip_std).square()) * load_gate
    return slip, quality, load_gate


def g1_phase_terms(velocity, angular_velocity, gravity, height, contact,
                     sole_height, sole_velocity, phase, joint_pos, joint_vel,
                     joint_acc, applied_torque, action_delta, soft_limits,
                     hip_roll_deviation, undesired_contacts, terminated,
                     target_height, target_speed=0.2, stance_fraction=0.55,
                     clearance=0.01, *, normal_forces, measured_forward_speed,
                     alternating_touchdown, touchdown_air_time,
                     foot_advance, body_advance, foot_lead,
                     support_average, support_elapsed, foot_air_time):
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
    excess = (sole_height - 0.03).clamp(min=0)
    lift = (sole_height / clearance).clamp(0,1) * torch.exp(-(excess / 0.02).square())
    # Gradual lift credit exists before the contact threshold is crossed.
    pressure = normal_forces.clamp(min=0) * contact
    shares = pressure / pressure.sum(dim=1,keepdim=True).clamp(min=1)
    unload = (1 - 2*shares).clamp(0,1)
    lift_score = (lift * supported * ~contact * unload).sum(dim=1) * safe * load_gate
    unloading = (unload * supported * (.25 + .75*lift)).sum(dim=1) * safe * load_gate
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
    rewards['unloading'] = WEIGHTS['unloading'] * unloading
    events['alternating_forward_touchdown'] *= 6.0
    penalties['support_bias'] = WEIGHTS['support_bias'] * (support_average[:,0]-.5).square() * (support_elapsed >= .8)
    penalties['prolonged_air'] = WEIGHTS['prolonged_air'] * ((foot_air_time-.45).clamp(min=0)/.45).square().sum(dim=1)
    penalties['lateral_velocity'] = WEIGHTS['lateral_velocity'] * velocity[:,1].square()
    penalties['base_angular_velocity'] = WEIGHTS['base_angular_velocity'] * angular_velocity[:,:2].square().sum(dim=1)
    penalties['excess_clearance'] = WEIGHTS['excess_clearance'] * ((excess/.03).square().clamp(max=9) * supported).sum(dim=1)
    penalties['feet_slide'] = WEIGHTS['feet_slide'] * slip
    swing_progress = ((phases-stance_fraction)/(1-stance_fraction)).clamp(0,1)
    swing_window = scheduled & (swing_progress > .2) & (swing_progress < .9)
    stance_window = (phases > .10) & (phases < stance_fraction-.05)
    # No positive contact-matching bonus: standing with both feet down costs
    # missed swing, and hopping cannot avoid the missing-support cost.
    penalties['missed_swing'] = WEIGHTS['missed_swing'] * (
        ((.008-sole_height)/.008).clamp(0,1) * swing_window).sum(dim=1) * safe
    penalties['missed_stance'] = WEIGHTS['missed_stance'] * (
        (~contact).float() * stance_window).sum(dim=1) * (~terminated)

    diagnostics = {'loaded_support_slip_m_s': slip, 'support_quality': quality, 'walking_gate': walking_gate,
                   'supported_lift': lift_score, 'forward_swing': swing_score,
                   'left_support_average': support_average[:,0], 'unloading': unloading}
    return rewards, penalties, events, diagnostics


def stable_transfer_step(age, pending, valid_landing, contact, normal_forces, sole_velocity, safe, dt):
    """One bonus after continuous loaded support following a qualified landing.

    A lost contact/load or unsafe body pose cancels the candidate. Resets must
    clear both age and pending, so episodes can never share credit.
    """
    supported = (contact & (normal_forces >= 20.0)
                 & (sole_velocity[:,:,:2].norm(dim=-1) <= 0.05) & safe.unsqueeze(1))
    active = (pending | valid_landing) & supported
    age = torch.where(active, torch.where(valid_landing, torch.zeros_like(age), age) + dt, 0.0)
    complete = active & (age >= 0.10 - 1e-6)
    pending = active & ~complete
    age = torch.where(pending, age, 0.0)
    return age, pending, EVENT_WEIGHTS['stable_load_transfer'] * complete.float().sum(dim=1)


def support_history_step(average, elapsed, normal_forces, dt):
    """EMA of load shares across two gait cycles; no requirement of equal instantaneous loads."""
    pressure = normal_forces.clamp(min=0)
    total = pressure.sum(dim=1,keepdim=True)
    shares = pressure / total.clamp(min=1)
    loaded = total[:,0] >= 10
    updated = average + (1-torch.exp(torch.tensor(-dt/1.6,device=average.device))) * (shares-average)
    return torch.where(loaded.unsqueeze(1),updated,average), elapsed + loaded.float()*dt


def qualified_landing_step(last_side, candidate):
    """Only real forward landings change side history; contact chatter cannot unlock a repeat."""
    single = candidate.sum(dim=1)==1
    side = candidate.long().argmax(dim=1)
    alternate = single & ((last_side < 0) | (last_side != side))
    qualified = candidate & alternate.unsqueeze(1)
    bonus = torch.where(single & (last_side < 0), .1,
                        torch.where(alternate, .6, 0.0))
    return torch.where(single,side,last_side), qualified, bonus


def contact_load_observations(contact, normal_forces):
    loads = torch.nan_to_num(normal_forces,nan=0.,posinf=200.,neginf=0.).clamp(0,200) * contact
    return torch.cat((contact.float(),loads/100),dim=1)
