"""Diagnostic COM target mapping under a fixed supporting-foot approximation."""
import numpy as np


def support_com_jacobian(kin,names,q,side,root_rotation,epsilon=1e-5):
    foot='/World/HumanoidRobot/'+('RP_Calf_Foot','RP_Calf_Foot2')[side]
    initial=kin.poses(dict(zip(names,q)))[foot]
    world_rotation=root_rotation@initial[:3,:3]
    def position(angles):
        poses,com,_=kin.evaluate(dict(zip(names,angles)));support=poses[foot]
        rotation=world_rotation@support[:3,:3].T
        return (rotation@(com-support[:3,3]))[:2]
    columns=[]
    for i in range(len(q)):
        d=np.zeros(len(q));d[i]=epsilon
        columns.append((position(q+d)-position(q-d))/(2*epsilon))
    return np.stack(columns,axis=1)


def com_target_correction(jacobian,error,velocity,kp,kd,max_angle=np.deg2rad(6),damping=.02):
    if kp<0 or kd<0 or max_angle<=0 or damping<=0:raise ValueError('Invalid controller settings')
    j=np.asarray(jacobian);desired=kp*np.asarray(error)+kd*np.asarray(velocity)
    if not (np.isfinite(j).all() and np.isfinite(desired).all()):raise ValueError('Nonfinite COM feedback')
    delta=-j.T@np.linalg.solve(j@j.T+damping**2*np.eye(2),desired)
    return np.clip(delta,-max_angle,max_angle)
