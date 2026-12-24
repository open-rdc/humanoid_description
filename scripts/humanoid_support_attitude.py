"""Small diagnostic joint-target corrections; unchanged physical/control limits."""
import numpy as np
from scipy.spatial.transform import Rotation


def supporting_foot_attitude_jacobian(kin,names,q,support_side,target_rotation,epsilon=1e-5):
    foot='/World/HumanoidRobot/'+('RP_Calf_Foot','RP_Calf_Foot2')[support_side]
    reference=kin.poses(dict(zip(names,q)))[foot]
    world_foot_rotation=target_rotation@reference[:3,:3]
    def error(angles):
        foot_rotation=kin.poses(dict(zip(names,angles)))[foot][:3,:3]
        root=world_foot_rotation@foot_rotation.T
        return Rotation.from_matrix(target_rotation.T@root).as_rotvec()[:2]
    columns=[]
    for i in range(len(q)):
        delta=np.zeros(len(q));delta[i]=epsilon
        columns.append((error(q+delta)-error(q-delta))/(2*epsilon))
    return np.stack(columns,axis=1)


def attitude_target_correction(jacobian,error,angular_velocity,kp,kd,max_angle=np.deg2rad(3),damping=.05):
    if kp<0 or kd<0 or damping<=0 or max_angle<=0:raise ValueError('Invalid attitude gains or bounds')
    j=np.asarray(jacobian);desired=kp*np.asarray(error)+kd*np.asarray(angular_velocity)
    correction=-j.T@np.linalg.solve(j@j.T+damping**2*np.eye(2),desired)
    return np.clip(correction,-max_angle,max_angle)
