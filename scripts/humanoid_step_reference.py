"""Bounded diagnostic references in the adopted six-action ordering; not a policy."""
import numpy as np


def mirror_actions(actions):
    a=np.asarray(actions,dtype=float)
    if a.shape[-1]!=6 or not np.isfinite(a).all():raise ValueError('Finite six-action input required')
    return a[..., [1,0,3,2,5,4]]*np.array([1,1,-1,-1,1,1])


def reference_action(actions,step,time_scale=1.,amplitude=1.):
    a=np.asarray(actions,dtype=float)
    if a.ndim!=2 or a.shape[1]!=6 or len(a)==0 or not np.isfinite(a).all():raise ValueError('Nonempty finite (N,6) reference required')
    if step<0 or time_scale<=0 or not 0<=amplitude<=1:raise ValueError('Invalid reference settings')
    index=min(float(step)/time_scale,len(a)-1);left=int(index);right=min(left+1,len(a)-1);fraction=index-left
    return np.clip(amplitude*((1-fraction)*a[left]+fraction*a[right]),-1,1)


def mirror_observations(observation):
    """Sagittal reflection for the established G1 32/36-vector layout."""
    import torch
    if observation.shape[-1] not in (32,36):raise ValueError('Expected G1 32/36 observations')
    result=observation.clone()
    result[...,0:3]*=result.new_tensor([1,-1,1])
    result[...,3:6]*=result.new_tensor([-1,1,-1])
    result[...,6:9]*=result.new_tensor([1,-1,1])
    result[...,9:12]*=result.new_tensor([1,-1,-1])
    index=torch.tensor([1,0,3,2,5,4],device=result.device)
    signs=result.new_tensor([1,1,-1,-1,1,1])
    for start in (12,18,24):result[...,start:start+6]=observation[...,start:start+6].index_select(-1,index)*signs
    result[...,30:32]*=-1
    if observation.shape[-1]==36:
        result[...,32:34]=observation[...,32:34].flip(-1)
        result[...,34:36]=observation[...,34:36].flip(-1)
    return result


def mirror_action_tensor(action):
    import torch
    index=torch.tensor([1,0,3,2,5,4],device=action.device)
    return action.index_select(-1,index)*action.new_tensor([1,1,-1,-1,1,1])
