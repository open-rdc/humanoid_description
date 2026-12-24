"""Contact-aware gait terms; independent of Isaac Sim so their behavior is testable."""

import math

import torch


def walking_terms(forward_velocity, contact, phase, sole_velocity, cfg):
    # Subtract the standstill baseline: zero speed earns zero tracking reward.
    target = cfg.target_forward_velocity
    sigma = cfg.velocity_tracking_sigma
    baseline = math.exp(-(target / sigma) ** 2)
    tracking = ((torch.exp(-((forward_velocity - target) / sigma).square()) - baseline)
                / (1.0 - baseline)).clamp(-1.0, 1.0)
    progress = (forward_velocity / target).clamp(-1.0, 1.0)
    # Contact matching alone must not reward standing or marching in place.
    motion_gate = (forward_velocity / 0.20).clamp(0.0, 1.0)
    moving_tracking = motion_gate  # retain a learning signal at low forward speed
    phases = torch.stack((phase, (phase + 0.5).remainder(1.0)), dim=1)
    desired_contact = phases < cfg.gait_stance_fraction
    phase_contact = (contact == desired_contact).float().mean(dim=1) * moving_tracking
    # Only actual ground contacts count as slip; a swing foot is free to move.
    slip = (sole_velocity[:, :, :2].square().sum(dim=-1) * contact).sum(dim=1)
    flight = (~contact.any(dim=1)).float()
    return {"tracking": tracking, "progress": progress, "phase_contact": phase_contact,
            "slip": slip, "flight": flight}


def planar_heading(quaternion):
    """World horizontal unit heading for scalar-first quaternions."""
    w, x, y, z = quaternion.unbind(dim=-1)
    yaw = torch.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    return torch.stack((torch.cos(yaw), torch.sin(yaw), torch.zeros_like(yaw)), dim=-1)


def landing_terms(contact, air_time, alternating, foot_advance, body_advance,
                  foot_lead, advance_delta, swing_active, forward_speed, cfg):
    """Reward an actual forward step, rather than lifting and replacing a foot."""
    valid_air = (air_time >= cfg.min_air_time_s) & (air_time <= cfg.max_air_time_s)
    # The other foot must be supporting the body when this foot lands.
    supported = contact & contact.flip(dims=(1,))
    valid = (alternating & valid_air & supported
             & (foot_advance >= cfg.min_step_advance_m)
             & (body_advance >= cfg.min_step_body_advance_m)
             & (foot_lead >= cfg.min_landing_lead_m))
    distance = (foot_advance / cfg.target_step_advance_m).clamp(0, 1)
    step = (distance * valid).sum(dim=1)
    # Signed swing increments: moving a foot backward undoes its earlier credit.
    # Require the body to be moving forward too; stationary leg waving earns zero.
    motion_gate = (forward_speed / 0.15).clamp(0, 1)
    swing = ((advance_delta / cfg.target_step_advance_m).clamp(-0.25, 0.25)
             * swing_active).sum(dim=1) * motion_gate
    air_reward = ((air_time - cfg.min_air_time_s).clamp(0, 0.20) * valid).sum(dim=1)
    return {"step": step, "swing": swing, "valid_landing": valid, "air_time": air_reward}


def knee_swing_terms(flexion, contact, phase, forward_speed, cfg):
    """Encourage flexion during supported, forward-moving swing, not crouching.

    flexion is measured from each knee's estimated extension stop, in radians.
    The target rises smoothly from 10 degrees to 45 and returns before landing.
    """
    phases = torch.stack((phase, (phase + 0.5).remainder(1.0)), dim=1)
    swing_fraction = ((phases - cfg.gait_stance_fraction)
                      / (1.0 - cfg.gait_stance_fraction)).clamp(0, 1)
    target = (cfg.swing_knee_edge_rad +
              (cfg.swing_knee_peak_rad - cfg.swing_knee_edge_rad)
              * torch.sin(math.pi * swing_fraction))
    active = ((phases >= cfg.gait_stance_fraction) & ~contact
              & contact.flip(dims=(1,)))
    tracking = torch.exp(-((flexion - target) / cfg.swing_knee_sigma_rad).square())
    straight_baseline = torch.exp(-(target / cfg.swing_knee_sigma_rad).square())
    score = ((tracking - straight_baseline) / (1 - straight_baseline).clamp(min=1e-6)).clamp(0, 1)
    motion = (forward_speed / 0.20).clamp(0, 1)
    return {'reward': (score * active).sum(dim=1) * motion,
            'active': active, 'target': target}
