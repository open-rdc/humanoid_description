"""Sole grip, contact-point slip and knee clearance for opposite-step learning."""
import numpy as np
import torch
from humanoid_landing_lift_task import LandingLiftTask, SETTINGS as LIFT_SETTINGS, WEIGHTS as LIFT_WEIGHTS, EVENT_WEIGHTS as LIFT_EVENTS
from humanoid_step_reference import mirror_observations, mirror_action_tensor

MATERIAL = dict(static_friction=1.0, dynamic_friction=.8, restitution=0.,
                friction_combine_mode='average', restitution_combine_mode='average')
SETTINGS = {**LIFT_SETTINGS, 'knee_clearance_m': .02, 'failure_cost': 2.,
            'friction_assumption': 'provisional rubber-like soles and dry floor; not measured',
            'mirror_loss_coeff': .05}
WEIGHTS = {**LIFT_WEIGHTS, 'feet_slide': 5., 'goal_drag': 3.,
           'fast_contact_slip': .5, 'knee_proximity': 2.}
EVENT_WEIGHTS = {**LIFT_EVENTS, 'failure_cost': 2.}


def contact_point_velocity(position, linear, angular, point):
    valid = torch.isfinite(point).all(-1)
    lever = torch.where(valid[...,None], point-position, torch.zeros_like(position))
    return linear + torch.cross(angular, lever, dim=-1), valid


def grip_penalties(contact, contact_velocity, goal, knee_heights):
    speed = contact_velocity[...,:2].norm(dim=-1)
    own = contact.gather(1,goal[:,None])[:,0]
    return {
        'feet_slide': 5.*(speed*contact).sum(1),
        'goal_drag': 3.*speed.gather(1,goal[:,None])[:,0]*own,
        'fast_contact_slip': .5*(((speed-.03)/.1).clamp(0,3).square()*contact).sum(1),
        'knee_proximity': 2.*(1-knee_heights/.02).clamp(0,1).square().sum(1),
    }


def mirror_grip_observations(obs):
    if obs.shape[-1] != 46:
        raise ValueError('Grip symmetry expects 46 observations')
    result=obs.clone()
    result[...,:36]=mirror_observations(obs[...,:36])
    for start in (36,38,40,42):
        result[...,start:start+2]=obs[...,start:start+2].flip((-1,))
    return result


def grip_symmetry_augmentation(obs=None, actions=None, env=None):
    """Original followed by approximate sagittal mirror; regularization only."""
    if obs is not None:
        mirrored = mirror_grip_observations(obs) if isinstance(obs,torch.Tensor) else obs.apply(mirror_grip_observations)
        obs = torch.cat((obs,mirrored),dim=0)
    if actions is not None:
        actions = torch.cat((actions,mirror_action_tensor(actions)),dim=0)
    return obs,actions


def bind_grip_material():
    """Apply only to soles in env_0 before cloning; leave model files unchanged."""
    from isaaclab.sim import RigidBodyMaterialCfg, bind_physics_material
    cfg=RigidBodyMaterialCfg(**MATERIAL)
    path='/World/Materials/HumanoidSoleGrip'
    cfg.func(path,cfg)
    for name in ('RP_Calf_Foot','RP_Calf_Foot2'):
        bind_physics_material(f'/World/envs/env_0/HumanoidRobot/HumanoidRobot/{name}',path)


def knee_support_geometry(usd_path,names):
    from pxr import Usd,UsdGeom
    from humanoid_sole_geometry import padded_foot_support_vertices,verify_support_extrema
    stage=Usd.Stage.Open(usd_path);cache=UsdGeom.XformCache();bodies=[]
    for name in names:
        body=stage.GetPrimAtPath(f'/World/HumanoidRobot/{name}')
        inverse=cache.GetLocalToWorldTransform(body).GetInverse();parts=[]
        for prim in Usd.PrimRange(body,Usd.TraverseInstanceProxies()):
            if '/collisions/' in str(prim.GetPath()) and prim.IsA(UsdGeom.Mesh):
                points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),dtype=float)
                matrix=np.asarray(cache.GetLocalToWorldTransform(prim)*inverse)
                parts.append(points @ matrix[:3,:3]+matrix[3,:3])
        if not parts:raise ValueError('No collision mesh for '+name)
        bodies.append(np.concatenate(parts))
    points,counts=padded_foot_support_vertices(bodies)
    verify_support_extrema(bodies,points)
    return points,counts


class LandingGripTask(LandingLiftTask):
    def __init__(self,env,path,usd_path):
        super().__init__(env,path,usd_path)
        self.material_readback=apply_runtime_sole_grip(env)
        self.knee_names=[s.body_names[0] for s in env._knee_sensors]
        self.knee_ids=[env.robot.body_names.index(n) for n in self.knee_names]
        points,self.knee_support_counts=knee_support_geometry(usd_path,self.knee_names)
        self.knee_points=torch.tensor(points,device=env.device,dtype=torch.float32)

    def knee_heights(self):
        from isaaclab.utils.math import quat_apply
        e=self.env;d=e.robot.data;n=self.knee_points.shape[1]
        quat=d.body_link_quat_w[:,self.knee_ids,None,:].expand(-1,-1,n,-1)
        points=self.knee_points[None].expand(e.num_envs,-1,-1,-1)
        world=quat_apply(quat.reshape(-1,4),points.reshape(-1,3)).reshape(e.num_envs,len(self.knee_ids),n,3)
        heights=d.body_link_pos_w[:,self.knee_ids,2]+world[:,:,:,2].amin(2)-e.scene.env_origins[:,None,2]
        return heights.reshape(e.num_envs,2,e._knee_bodies_per_side).amin(2)

    def reward(self,common,normal_forces):
        e=self.env;data=e.robot.data
        point=torch.stack([s.data.contact_pos_w[:,0,0,:] for s in e._foot_sensors],1)
        velocities,valid=contact_point_velocity(data.body_link_pos_w[:,e._feet_ids],
            data.body_link_lin_vel_w[:,e._feet_ids],data.body_link_ang_vel_w[:,e._feet_ids],point)
        # All inherited slip terms now use contact-point velocity, not link origin.
        revised=list(common);revised[6]=velocities
        reward=super().reward(tuple(revised),normal_forces)
        new=grip_penalties(e._foot_contact,velocities,self.goal,self.knee_heights())
        speed=velocities[...,:2].norm(dim=-1)
        old_slide=3.*(speed*e._foot_contact).sum(1)
        old_drag=2.*speed.gather(1,self.goal[:,None])[:,0]*e._foot_contact.gather(1,self.goal[:,None])[:,0]
        reward -= (sum(new.values())-old_slide-old_drag)*e.step_dt
        reward -= e._physical_fall_mask.float()  # Total failure cost is 2.
        for key,value in new.items():e.extras['log']['Penalty/'+key]=value.mean()
        e.extras['log']['Contact/slip_m_s']=(speed*e._foot_contact).sum()/e._foot_contact.sum().clamp(min=1)
        e.extras['log']['Contact/point_valid_fraction']=(valid&e._foot_contact).float().sum()/e._foot_contact.sum().clamp(min=1)
        if hasattr(e,'_eval_snapshot'):
            heights=self.knee_heights()
            for side in (0,1):e._eval_snapshot[f'knee/{side}/clearance_m']=heights[:,side].clone()
        return reward


def initialize_grip_actor(runner,checkpoint,model_usd,allowed_profiles=('lift','grip')):
    """Reuse actor only; critic, optimizer and iteration counter remain fresh."""
    import json
    from pathlib import Path
    checkpoint=Path(checkpoint).expanduser().resolve()
    metadata=json.loads((checkpoint.parent/'task_config.json').read_text())
    if metadata.get('g1_profile') not in allowed_profiles or metadata.get('observation_space')!=46:
        raise ValueError('Actor initialization needs a compatible 46-observation lift/grip policy')
    if Path(metadata['model_usd']).resolve()!=Path(model_usd).resolve():
        raise ValueError('Actor source model differs from the approved training model')
    saved=torch.load(str(checkpoint),map_location=runner.device,weights_only=False)['model_state_dict']
    current=runner.alg.policy.state_dict();copied=[]
    for name,value in saved.items():
        if name.startswith('actor.') or name in ('std','log_std'):
            if name not in current or current[name].shape!=value.shape:
                raise ValueError('Actor shape mismatch: '+name)
            current[name]=value;copied.append(name)
    if not any(n.startswith('actor.') for n in copied):raise ValueError('No actor parameters found')
    runner.alg.policy.load_state_dict(current,strict=True)
    return copied


def sole_material_properties(materials,body_names,shape_counts):
    """Change sole shapes only; keep every other body's material untouched."""
    if sum(shape_counts)!=materials.shape[1]:raise ValueError('Material shape mapping mismatch')
    revised=materials.clone();indices=[];offset=0;found=[]
    for name,count in zip(body_names,shape_counts):
        if name in ('RP_Calf_Foot','RP_Calf_Foot2'):
            revised[:,offset:offset+count,:]=revised.new_tensor([1.,.8,0.])
            indices.extend(range(offset,offset+count));found.append(name)
        offset+=count
    if set(found)!={'RP_Calf_Foot','RP_Calf_Foot2'} or not indices:raise ValueError('Both sole shape sets are required')
    return revised,indices


def apply_runtime_sole_grip(env):
    """PhysX material readback is required: USD binding alone may be overridden."""
    robot=env.robot;view=robot.root_physx_view
    counts=[robot._physics_sim_view.create_rigid_body_view(path).max_shapes for path in view.link_paths[0]]
    before=view.get_material_properties().clone()
    revised,indices=sole_material_properties(before,robot.body_names,counts)
    view.set_material_properties(revised,torch.arange(env.num_envs,dtype=torch.int32,device='cpu'))
    after=view.get_material_properties()
    torch.testing.assert_close(after,revised,rtol=1e-5,atol=1e-6)
    return {'shape_indices':indices,'before':before[0,indices].tolist(),
            'after':after[0,indices].tolist(),'verified_env_count':env.num_envs}
