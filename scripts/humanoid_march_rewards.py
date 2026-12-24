"""In-place marching: actual alternating clearance, without a forward command."""
import math
import torch


def marching_terms(phase, contact, sole_height, displacement_xy, foot_offset_xy,
                   cfg):
    phases = torch.stack((phase, (phase + 0.5).remainder(1.0)), dim=1)
    swing = phases >= cfg.gait_stance_fraction
    progress = ((phases - cfg.gait_stance_fraction) /
                (1.0 - cfg.gait_stance_fraction)).clamp(0, 1)
    target = cfg.march_clearance_m * torch.sin(math.pi * progress)
    # Grounded feet get zero lift credit; both-airborne hopping also gets zero.
    supported_swing = swing & ~contact & contact.flip(dims=(1,))
    lift_gate = (sole_height / 0.008).clamp(0, 1)
    baseline = torch.exp(-(target / 0.015).square())
    tracking = torch.exp(-((sole_height - target) / 0.015).square())
    lift_score = ((tracking - baseline) / (1 - baseline).clamp(min=1e-6)).clamp(0, 1)
    rewards = {'alternating_lift': 2.5 * (lift_score * lift_gate * supported_swing).sum(dim=1)}
    penalties = {
        'drift': 0.5 * (displacement_xy / 0.10).square().sum(dim=1).clamp(max=16),
        'foot_horizontal_drift': 0.25 * (foot_offset_xy / 0.05).square().sum(dim=(1, 2)).clamp(max=16),
        'both_airborne': 2.0 * (~contact.any(dim=1)).float(),
        'excessive_lift': ((sole_height - 0.06).clamp(min=0) / 0.03).square().sum(dim=1),
    }
    return rewards, penalties, target
