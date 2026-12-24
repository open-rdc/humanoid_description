"""Diagnostic static compensation assuming one supporting foot can supply its wrench.

No external support is applied. The required contact wrench may be infeasible
once the COM leaves the sole; this calculation is not a balance controller.
"""
import numpy as np


def compensation_torques(kin, names, q, support_side, root_rotation):
    poses, com, _ = kin.evaluate(dict(zip(names,q)))
    rotation=np.asarray(root_rotation)
    com=rotation@com
    support='/World/HumanoidRobot/'+('RP_Calf_Foot','RP_Calf_Foot2')[support_side]
    foot_origin=rotation@poses[support][:3,3]
    force=np.array([0.,0.,kin.mass*9.81])
    moment=np.cross(com-foot_origin,force)
    children={}
    for joint in kin.joints:children.setdefault(joint['parent'],[]).append(joint['child'])
    def descendants(path):
        result={path}
        for child in children.get(path,[]):result.update(descendants(child))
        return result
    joints={joint['name']:joint for joint in kin.joints}
    torques=[]
    for name in names:
        joint=joints[name];frame=poses[joint['parent']]@joint['frame0']
        axis=rotation@frame[:3,'XYZ'.index(joint['axis'])]
        pivot=rotation@frame[:3,3];subtree=descendants(joint['child'])
        total=np.zeros(3)
        for path in subtree:
            body=kin.bodies[path]
            center=rotation@(poses[path][:3,:3]@body['com']+poses[path][:3,3])
            total+=np.cross(center-pivot,np.array([0,0,-body['mass']*9.81]))
        if support in subtree:total+=np.cross(foot_origin-pivot,force)+moment
        torques.append(-float(axis@total))
    return np.asarray(torques)


def potential_difference_torques(kin,names,q,support_side,root_rotation,epsilon=1e-5):
    """Independent virtual-work sign/units check with the supporting foot pose locked."""
    foot='/World/HumanoidRobot/'+('RP_Calf_Foot','RP_Calf_Foot2')[support_side]
    reference=kin.poses(dict(zip(names,q)))[foot]
    reference_rotation=np.asarray(root_rotation)@reference[:3,:3]
    def energy(angles):
        poses,com,_=kin.evaluate(dict(zip(names,angles)))
        support=poses[foot]
        rotation=reference_rotation@support[:3,:3].T
        center=rotation@(com-support[:3,3])
        return kin.mass*9.81*center[2]
    values=[]
    for index in range(len(q)):
        delta=np.zeros(len(q));delta[index]=epsilon
        values.append((energy(q+delta)-energy(q-delta))/(2*epsilon))
    return np.asarray(values)


def double_support_torques(kin,names,q,root_rotation,load_shares=(.5,.5),contact_points=None):
    """Static contact-force approximation at each sole center; no external force is applied."""
    shares=np.asarray(load_shares,dtype=float)
    if shares.shape!=(2,) or np.any(shares<0) or not np.isclose(shares.sum(),1):
        raise ValueError('Two nonnegative load shares summing to one required')
    poses,com,feet=kin.evaluate(dict(zip(names,q)));rotation=np.asarray(root_rotation)
    support_paths=['/World/HumanoidRobot/'+name for name in ('RP_Calf_Foot','RP_Calf_Foot2')]
    centers=[]
    for points in feet:
        world=points@rotation.T
        centers.append(world[world[:,2]<=world[:,2].min()+.002].mean(axis=0))
    if contact_points is not None:
        provided=np.asarray(contact_points,dtype=float)
        if provided.shape!=(2,3) or not np.isfinite(provided).all():raise ValueError('Finite (2,3) root-relative contact points required')
        centers=list(provided)
    forces=[np.array([0.,0.,kin.mass*9.81*share]) for share in shares]
    children={}
    for joint in kin.joints:children.setdefault(joint['parent'],[]).append(joint['child'])
    def descendants(path):
        result={path}
        for child in children.get(path,[]):result.update(descendants(child))
        return result
    joints={joint['name']:joint for joint in kin.joints};torques=[]
    gravity_moment=np.cross(rotation@com,np.array([0,0,-kin.mass*9.81]))
    residual=gravity_moment+sum((np.cross(p,f) for p,f in zip(centers,forces)),start=np.zeros(3))
    for name in names:
        joint=joints[name];frame=poses[joint['parent']]@joint['frame0']
        axis=rotation@frame[:3,'XYZ'.index(joint['axis'])];pivot=rotation@frame[:3,3];subtree=descendants(joint['child'])
        moment=np.zeros(3)
        for path in subtree:
            body=kin.bodies[path];center=rotation@(poses[path][:3,:3]@body['com']+poses[path][:3,3])
            moment+=np.cross(center-pivot,np.array([0,0,-body['mass']*9.81]))
        for path,center,force in zip(support_paths,centers,forces):
            if path in subtree:moment+=np.cross(center-pivot,force)
        torques.append(-float(axis@moment))
    return np.asarray(torques),residual
