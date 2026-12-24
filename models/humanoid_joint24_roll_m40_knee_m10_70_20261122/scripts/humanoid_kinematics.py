"""USD joint-tree kinematics for stance selection; angles are radians."""
import math
import numpy as np


def quaternion_matrix(quat):
    w=float(quat.GetReal());x,y,z=map(float,quat.GetImaginary())
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def joint_frame(position, rotation):
    m=np.eye(4);m[:3,:3]=quaternion_matrix(rotation);m[:3,3]=position
    return m


def axis_rotation(axis, angle):
    c,s=math.cos(angle),math.sin(angle)
    if axis=='X': r=[[1,0,0],[0,c,-s],[0,s,c]]
    elif axis=='Y': r=[[c,0,s],[0,1,0],[-s,0,c]]
    elif axis=='Z': r=[[c,-s,0],[s,c,0],[0,0,1]]
    else: raise ValueError(axis)
    m=np.eye(4);m[:3,:3]=r;return m


class HumanoidKinematics:
    def __init__(self, usd_path):
        from pxr import Usd,UsdPhysics,UsdGeom
        self.stage=Usd.Stage.Open(usd_path)
        self.body_root='/World/HumanoidRobot/waist_link'
        self.bodies={}
        self.joints=[]
        cache=UsdGeom.XformCache()
        for prim in self.stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                self.bodies[str(prim.GetPath())]={
                    'mass':float(prim.GetAttribute('physics:mass').Get()),
                    'com':np.array(prim.GetAttribute('physics:centerOfMass').Get(),dtype=float),
                    'authored_pose':np.asarray(cache.GetLocalToWorldTransform(prim)).T,
                }
            if prim.IsA(UsdPhysics.Joint) and prim.GetAttribute('physics:jointEnabled').Get():
                joint=UsdPhysics.Joint(prim);b0=joint.GetBody0Rel().GetTargets();b1=joint.GetBody1Rel().GetTargets()
                if not b0 or not b1:continue
                self.joints.append({'name':prim.GetName(),'parent':str(b0[0]),'child':str(b1[0]),
                    'frame0':joint_frame(joint.GetLocalPos0Attr().Get(),joint.GetLocalRot0Attr().Get()),
                    'inverse_frame1':np.linalg.inv(joint_frame(joint.GetLocalPos1Attr().Get(),joint.GetLocalRot1Attr().Get())),
                    'axis':prim.GetAttribute('physics:axis').Get() if prim.IsA(UsdPhysics.RevoluteJoint) else None})
        self.mass=sum(b['mass'] for b in self.bodies.values())
        self.foot_points=[]
        for name in ('RP_Calf_Foot','RP_Calf_Foot2'):
            foot=self.stage.GetPrimAtPath('/World/HumanoidRobot/'+name)
            inverse=cache.GetLocalToWorldTransform(foot).GetInverse();points=[]
            for prim in Usd.PrimRange(foot,Usd.TraverseInstanceProxies()):
                if prim.IsA(UsdGeom.Mesh) and '/collisions/' in str(prim.GetPath()):
                    m=np.asarray(cache.GetLocalToWorldTransform(prim)*inverse)
                    p=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),dtype=float)
                    points.append(p@m[:3,:3]+m[3,:3])
            self.foot_points.append(np.unique(np.concatenate(points),axis=0))

    def poses(self, angles):
        transforms={self.body_root:np.eye(4)}
        pending=list(self.joints)
        while pending:
            next_pending=[]
            for joint in pending:
                if joint['parent'] not in transforms:next_pending.append(joint);continue
                rotation=axis_rotation(joint['axis'],angles.get(joint['name'],0.)) if joint['axis'] else np.eye(4)
                transforms[joint['child']]=transforms[joint['parent']]@joint['frame0']@rotation@joint['inverse_frame1']
            if len(next_pending)==len(pending):raise ValueError('Joint graph disconnected from waist')
            pending=next_pending
        return transforms

    def evaluate(self, angles):
        poses=self.poses(angles)
        com=sum(b['mass']*(poses[path][:3,:3]@b['com']+poses[path][:3,3])
                for path,b in self.bodies.items())/self.mass
        points=[]
        for name,p in zip(('RP_Calf_Foot','RP_Calf_Foot2'),self.foot_points):
            m=poses['/World/HumanoidRobot/'+name];points.append(p@m[:3,:3].T+m[:3,3])
        return poses,com,points


def relocate_preview_pivot(kinematics, joint_name, pivot_name, reference_angles):
    """Move a hinge to another joint's position, preserving the reference pose.

    Mutates only this in-memory joint tree. The hinge axis is retained; the
    target joint need not be revolute. No URDF/USD source is modified.
    """
    joints = {joint['name']: joint for joint in kinematics.joints}
    hinge, pivot = joints[joint_name], joints[pivot_name]
    if hinge['axis'] not in ('X', 'Y', 'Z'):
        raise ValueError('Only a revolute hinge can be relocated')
    poses = kinematics.poses(reference_angles)
    world_frame = poses[hinge['parent']] @ hinge['frame0']
    pivot_frame = poses[pivot['parent']] @ pivot['frame0']
    world_frame[:3, 3] = pivot_frame[:3, 3]
    hinge['frame0'] = np.linalg.inv(poses[hinge['parent']]) @ world_frame
    hinge['inverse_frame1'] = (axis_rotation(hinge['axis'], -reference_angles.get(joint_name, 0.0))
                               @ np.linalg.inv(world_frame) @ poses[hinge['child']])
    return world_frame[:3, 3].copy()
