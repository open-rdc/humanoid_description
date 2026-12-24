"""Construct a small torso lean while preserving sole position/orientation."""
import math
import numpy as np
from scipy.optimize import least_squares


def lean_rotation(degrees):
    angle=math.radians(degrees);c,s=math.cos(angle),math.sin(angle)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])


def solve_forward_lean(kin,names,nominal,start_height,degrees):
    if not 0<=degrees<=4:raise ValueError('Diagnostic lean must be 0..4 degrees')
    q0=np.array([nominal[n] for n in names]);poses0,com0,feet0=kin.evaluate(nominal)
    root0=np.array([0.,0.,start_height]);rotation=lean_rotation(degrees)
    centers0=np.array([p.mean(0)+root0 for p in feet0])
    foot_names=['/World/HumanoidRobot/RP_Calf_Foot','/World/HumanoidRobot/RP_Calf_Foot2']
    target_com_x=com0[0]+degrees*.0025  # 5mm at 2deg, 10mm at 4deg.
    def evaluate(x):
        q=dict(zip(names,x[:6]));poses,com,feet=kin.evaluate(q);root=np.array([x[6],0.,x[7]])
        centers=np.array([p.mean(0)@rotation.T+root for p in feet])
        orientation=np.concatenate([(rotation@poses[n][:3,:3]-poses0[n][:3,:3]).ravel() for n in foot_names])
        return poses,com,feet,root,centers,orientation
    def residual(x):
        _,com,_,root,centers,orientation=evaluate(x)
        world_com=rotation@com+root
        return np.concatenate(((centers-centers0).ravel()/.001,orientation/.01,
            [(world_com[0]-target_com_x)/.003,(world_com[1]-com0[1])/.003],.01*(x[:6]-q0)/.1))
    initial=np.r_[q0,0.,start_height]
    lower=np.r_[q0-.2,-.08,start_height-.04];upper=np.r_[q0+.2,.08,start_height+.04]
    result=least_squares(residual,initial,bounds=(lower,upper),max_nfev=250,ftol=1e-10,xtol=1e-10,gtol=1e-10)
    poses,com,feet,root,centers,orientation=evaluate(result.x)
    world_feet=[p@rotation.T+root for p in feet]
    center_error=float(np.linalg.norm(centers-centers0,axis=1).max())
    rotation_error=[]
    for name in foot_names:
        delta=rotation@poses[name][:3,:3]@poses0[name][:3,:3].T
        rotation_error.append(math.degrees(math.acos(np.clip((np.trace(delta)-1)/2,-1,1))))
    if not result.success or center_error>.001 or max(rotation_error)>.5:raise RuntimeError('Cannot preserve sole geometry for requested lean')
    world_com=rotation@com+root
    if degrees and world_com[0]<=com0[0]:raise RuntimeError('Requested forward lean moved COM backward')
    return {'pitch_deg':degrees,'joint_positions':dict(zip(names,result.x[:6].tolist())),
        'root_xyz':root.tolist(),'root_quaternion_wxyz':[math.cos(math.radians(degrees)/2),0.,math.sin(math.radians(degrees)/2),0.],
        'com_forward_shift_m':float(world_com[0]-com0[0]),'sole_center_error_m':center_error,
        'sole_orientation_error_deg':rotation_error,'sole_min_z_m':[float(p[:,2].min()) for p in world_feet]}
