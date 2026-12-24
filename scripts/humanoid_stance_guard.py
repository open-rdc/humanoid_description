"""Load-aware knee target guard; mechanical limits and gains are unchanged."""
import torch


def guard_stance_targets(targets,loads,weight,knee_indices,cap,dt,max_target_speed,previous):
    gate=((loads/weight-.35)/.30).clamp(0,1)
    guarded=targets.clone();knee=guarded[:,knee_indices]
    bound=torch.as_tensor(cap,device=targets.device,dtype=targets.dtype)
    if bound.ndim==1:bound=bound[:,None]
    guarded[:,knee_indices]=knee-gate*(knee-bound).clamp(min=0)
    # Same slew limit as the base position controller, including guard entry.
    return previous+(guarded-previous).clamp(-max_target_speed*dt,max_target_speed*dt),gate
