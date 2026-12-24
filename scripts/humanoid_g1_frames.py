"""Keep command, observation, reward and episode-forward directions consistent."""
import torch


def resolve_g1_settings(profile=None, forward_axis=None, metadata=None, has_checkpoint=False):
    metadata = metadata or {}
    profile = profile or (metadata.get('g1_profile', 'baseline') if has_checkpoint else 'contact')
    forward_axis = forward_axis or (metadata.get('physical_front_axis', '-X') if has_checkpoint else '+X')
    if profile not in ('baseline', 'progress', 'contact', 'stride', 'balance', 'exchange', 'phase', 'landing', 'lift', 'grip', 'settle', 'grounded', 'advance', 'catch', 'transfer', 'steady', 'handoff', 'compact', 'loadshift', 'twostep', 'fourstep', 'sustain') or forward_axis not in ('+X', '-X'):
        raise ValueError('Invalid G1 profile or forward axis')
    if profile in ('contact', 'stride', 'balance', 'exchange', 'phase', 'landing', 'lift', 'grip', 'settle', 'grounded', 'advance', 'catch', 'transfer', 'steady', 'handoff', 'compact', 'loadshift', 'twostep', 'fourstep', 'sustain') and forward_axis != '+X':
        raise ValueError('Contact profile requires +X forward')
    experiment = ('g1_walk_v24_sustain_plusx' if profile == 'sustain' else
                  'g1_walk_v23_fourstep_plusx' if profile == 'fourstep' else
                  'g1_walk_v22_twostep_plusx' if profile == 'twostep' else
                  'g1_walk_v21_loadshift_plusx' if profile == 'loadshift' else
                  'g1_walk_v20_compact_plusx' if profile == 'compact' else
                  'g1_walk_v19_handoff_plusx' if profile == 'handoff' else
                  'g1_walk_v18_steady_plusx' if profile == 'steady' else
                  'g1_walk_v17_transfer_plusx' if profile == 'transfer' else
                  'g1_walk_v16_catch_plusx' if profile == 'catch' else
                  'g1_walk_v15_advance_plusx' if profile == 'advance' else
                  'g1_walk_v14_grounded_plusx' if profile == 'grounded' else
                  'g1_walk_v13_settle_plusx' if profile == 'settle' else
                  'g1_walk_v12_grip_plusx' if profile == 'grip' else
                  'g1_walk_v11_lift_plusx' if profile == 'lift' else
                  'g1_walk_v10_landing_plusx' if profile == 'landing' else
                  'g1_walk_v9_phase_plusx' if profile == 'phase' else
                  'g1_walk_v8_exchange_plusx' if profile == 'exchange' else
                  'g1_walk_v7_balance_plusx' if profile == 'balance' else
                  'g1_walk_v5_stride_plusx' if profile == 'stride' else
                  'g1_walk_v4_contact_plusx' if profile == 'contact' else
                  'g1_walk_v3_plusx' if forward_axis == '+X' else
                  'g1_walk_v2' if profile == 'progress' else 'g1_walk_v1')
    return profile, forward_axis, experiment


def forward_heading(quaternion, sign=1.0):
    if sign not in (-1, 1):
        raise ValueError('Forward sign must be +1 or -1')
    w, x, y, z = quaternion.unbind(dim=-1)
    yaw = torch.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    return sign * torch.stack((torch.cos(yaw), torch.sin(yaw), torch.zeros_like(yaw)), dim=-1)


def vectors_in_forward_frame(vectors, sign=1.0):
    if sign not in (-1, 1):
        raise ValueError('Forward sign must be +1 or -1')
    result = vectors.clone()
    result[..., :2] *= sign
    return result
