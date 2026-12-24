"""GPU static motor feedforward and bounded load feedback; no external wrench."""
import torch


def static_motor_torques(com_positions,pivots,axes,masses,subtree,points,shares,foot_subtree):
    gravity=torch.zeros_like(com_positions);gravity[...,2]=-9.81*masses
    lever=com_positions[:,None]-pivots[:,:,None]
    moment=(torch.cross(lever,gravity[:,None].expand_as(lever),dim=-1)*subtree[None,:,:,None]).sum(2)
    force=torch.zeros_like(points);force[...,2]=9.81*masses.sum(1)[:,None]*shares
    contact_lever=points[:,None]-pivots[:,:,None]
    moment+=(torch.cross(contact_lever,force[:,None].expand_as(contact_lever),dim=-1)*foot_subtree[None,:,:,None]).sum(2)
    return -(axes*moment).sum(2)


def desired_share(elapsed):
    t=(elapsed/1.).clamp(0,1);r=t*t*(3-2*t)
    return .5+.35*r


def roll_load_feedback(goal,target_share,filtered_left_share):
    left_target=torch.where(goal==0,target_share,1-target_share)
    left=(-.12*(left_target-filtered_left_share)).clamp(-.06,.06)
    return torch.stack((left,-left),1)


class LoadShiftController:
    def __init__(self,env,usd_path):
        from humanoid_kinematics import HumanoidKinematics
        e=env;kin=HumanoidKinematics(usd_path);device=e.device;self.env=e
        names=e._joint_names;body_names=list(e.robot.body_names);body_index={n:i for i,n in enumerate(body_names)}
        children={}
        for j in kin.joints:children.setdefault(j['parent'],[]).append(j['child'])
        def descendants(path):
            result={path}
            for child in children.get(path,[]):result.update(descendants(child))
            return result
        joints={j['name']:j for j in kin.joints};parents=[];local_axes=[];local_pivots=[];masks=[];feet=[]
        for name in names:
            j=joints[name];parents.append(body_index[j['parent'].rsplit('/',1)[-1]])
            local_axes.append(j['frame0'][:3,'XYZ'.index(j['axis'])]);local_pivots.append(j['frame0'][:3,3]);sub=descendants(j['child'])
            masks.append([any(p.rsplit('/',1)[-1]==b for p in sub) for b in body_names])
            feet.append([('/World/HumanoidRobot/'+n) in sub for n in ('RP_Calf_Foot','RP_Calf_Foot2')])
        self.parents=parents
        self.local_axes=torch.tensor(__import__('numpy').array(local_axes),device=device,dtype=torch.float32)
        self.local_pivots=torch.tensor(__import__('numpy').array(local_pivots),device=device,dtype=torch.float32)
        self.subtree=torch.tensor(masks,device=device);self.foot_subtree=torch.tensor(feet,device=device)
        self.masses=e.robot.root_physx_view.get_masses().to(device)
        self.ff=torch.zeros(e.num_envs,6,device=device);self.left_share=torch.full((e.num_envs,),.5,device=device)
        self.feedback=torch.zeros(e.num_envs,2,device=device)

    def reset(self,ids):
        self.ff[ids]=0;self.left_share[ids]=.5;self.feedback[ids]=0
        self.env._nominal_effort[ids]=0
        self.env.robot.set_joint_effort_target(self.env._nominal_effort[ids],joint_ids=self.env._joint_ids,env_ids=ids)

    def update(self,goal,target):
        from isaaclab.utils.math import quat_apply
        e=self.env;d=e.robot.data;N=e.num_envs
        loads=torch.stack([s.data.force_matrix_w[:,0,0,2].clamp(min=0) for s in e._foot_sensors],1)*e._foot_contact
        total=loads.sum(1);valid=total>=.5*9.81*self.masses.sum(1)
        shares=loads/total[:,None].clamp(min=1)
        measured=torch.where(valid,shares[:,0],self.left_share)
        self.left_share.lerp_(measured,.2)
        q=d.body_link_quat_w[:,self.parents];parent=d.body_link_pos_w[:,self.parents]
        axes=quat_apply(q.reshape(-1,4),self.local_axes[None].expand(N,-1,-1).reshape(-1,3)).reshape(N,6,3)
        pivots=parent+quat_apply(q.reshape(-1,4),self.local_pivots[None].expand(N,-1,-1).reshape(-1,3)).reshape(N,6,3)
        points=torch.stack([s.data.contact_pos_w[:,0,0,:] for s in e._foot_sensors],1)
        points=torch.where(torch.isfinite(points).all(2)[:,:,None],points,d.body_link_pos_w[:,e._feet_ids])
        requested=static_motor_torques(d.body_com_pos_w,pivots,axes,self.masses,self.subtree,points,shares,self.foot_subtree)
        requested=torch.where(valid[:,None],requested,torch.zeros_like(requested)).clamp(-7.5,7.5)
        self.ff.lerp_(requested,.2);e._nominal_effort.copy_(self.ff)
        self.feedback.copy_(roll_load_feedback(goal,target,self.left_share))
        return self.feedback
