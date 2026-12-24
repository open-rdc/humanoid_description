"""v28: same v27 policy/reward, mild reset/material variation, no support."""
import torch
from humanoid_line_walk_task import LineWalkTask

SETTINGS={'target_forward_m_s':.12,'observation_space':72,'nominal_env_fraction':.5,
 'robot_friction_factor_range':[.9,1.1],'ground_material_unchanged':True,
 'initial_yaw_range_deg':[-1.,1.],'initial_horizontal_velocity_range_m_s':[-.01,.01],
 'initial_joint_velocity_range_rad_s':[-.02,.02],'external_support':False,'horizons_s':[60.,90.,120.]}

def apply_material_factors(robot,factors):
    """Scale per-environment robot shape friction, preserve restitution and ratios."""
    view=robot.root_physx_view;materials=view.get_material_properties().clone();factors=factors.detach().cpu()
    if len(factors)!=len(materials) or not torch.isfinite(factors).all() or (factors<=0).any():raise ValueError('Invalid friction factors')
    materials[:,:,:2]*=factors[:,None,None]
    ids=torch.arange(len(materials),device='cpu',dtype=torch.int64)
    view.set_material_properties(materials,ids)
    readback=view.get_material_properties()
    if not torch.allclose(readback,materials,atol=1e-5,rtol=1e-5):raise ValueError('Friction readback differs')
    return {'factor_min':float(factors.min()),'factor_max':float(factors.max()),'verified_readback':True,'robot_shapes_scaled':True,'ground_unchanged':True}

def yaw_perturbed_quaternion(quaternion,yaw_deg):
    a=torch.deg2rad(yaw_deg)/2;c=torch.cos(a);s=torch.sin(a)
    w,x,y,z=quaternion.unbind(-1)
    return torch.stack((c*w-s*z,c*x-s*y,c*y+s*x,c*z+s*w),1)

def perturb_grounded_reset(env,task,ids,yaw_deg,linear_delta,joint_velocity_delta):
    """Rotate only around gravity: preserve all sole heights and joint positions."""
    if not len(ids):return
    chosen=task.indices[ids];root=task.tensors['root_state'][chosen].clone();root[:,:3]+=env.scene.env_origins[ids]
    root[:,3:7]=yaw_perturbed_quaternion(root[:,3:7],yaw_deg);root[:,7:9]+=linear_delta
    vel=task.tensors['joint_vel'][chosen].clone();vel[:,env._joint_ids]+=joint_velocity_delta
    env.robot.write_root_state_to_sim(root,env_ids=ids)
    env.robot.write_joint_state_to_sim(task.tensors['joint_pos'][chosen],vel,env_ids=ids)
    env._previous_joint_velocity[ids]=vel[:,env._joint_ids]
    # Episode reference heading is retained: small yaw is an observable line error.

class RobustLineWalkTask(LineWalkTask):
    def __init__(self,env,path,usd_path):
        super().__init__(env,path,usd_path)
        ids=torch.arange(env.num_envs,device=env.device)
        self.perturbed=(ids>=env.num_envs//2)&(env.num_envs>1)
        factors=torch.ones(env.num_envs,device=env.device)
        factors[self.perturbed]=torch.where(ids[self.perturbed]%2==0,.9,1.1)
        self.randomized_material_readback=apply_material_factors(env.robot,factors)

    def reset(self,env_ids,state_indices=None):
        super().reset(env_ids,state_indices)
        # During parent construction there is no reset call; guard for framework setup.
        if not hasattr(self,'perturbed'):return
        e=self.env;ids=torch.as_tensor(env_ids,device=e.device,dtype=torch.long);ids=ids[self.perturbed[ids]]
        n=len(ids)
        if not n:return
        yaw=2*torch.rand(n,device=e.device)-1
        linear=.02*torch.rand(n,2,device=e.device)-.01
        velocity=.04*torch.rand(n,6,device=e.device)-.02
        perturb_grounded_reset(e,self,ids,yaw,linear,velocity)
