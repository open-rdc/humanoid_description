"""Diagnostic load-blended position-target bounds, never mechanical stops."""
import torch


def limit_role_targets(targets,previous,nominal,loads,weight,stance_delta,
                       swing_delta,stance_knee_cap,swing_knee_cap,dt,max_speed):
    if targets.shape[-1]!=6:raise ValueError('Expected roll L/R, pitch L/R, knee L/R')
    support=((loads/weight-.2)/.4).clamp(0,1)
    gate=support.repeat(1,3)
    stance=targets.clamp(min=nominal-stance_delta,max=nominal+stance_delta)
    swing=targets.clamp(min=nominal-swing_delta,max=nominal+swing_delta)
    stance[:,4:6]=torch.minimum(stance[:,4:6],stance_knee_cap[:,None])
    swing[:,4:6]=torch.minimum(swing[:,4:6],swing_knee_cap[:,None])
    blended=swing+gate*(stance-swing)
    return previous+(blended-previous).clamp(-max_speed*dt,max_speed*dt),support
