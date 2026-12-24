"""Capture genuine Isaac Lab RGB renders of the approved v35 robot, no learning."""
from pathlib import Path
import sys,runpy,json,traceback,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'records/thesis_knee_bent_20261224';OUT.mkdir(exist_ok=True)
CHECKPOINT=ROOT/'logs/rsl_rl/humanoid_6dof_g1_walk_v35_recovery_refine_plusx/2026-12-05_13-18-16_073821/model_1250.pt'
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--checkpoint',str(CHECKPOINT),'--num_envs','1','--headless','--enable_cameras','--device','cuda:0','--play','--play_steps','1','--kit_args=--/renderer/multiGpu/enabled=false --/renderer/activeGpu=0']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='thesis_model_capture');app=ns['simulation_app']
import torch
from PIL import Image
from pxr import UsdGeom,UsdLux,Gf,UsdPhysics
from isaaclab.sim.utils import get_current_stage
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=1;cfg.sim.device='cuda:0';cfg.seed=42;cfg.episode_length_s=120.;cfg.target_forward_velocity=0.;cfg.action_scale=(.6,.6,.25,.25,.25,.25);cfg.march_clearance_m=.01
 cfg.viewer.eye=(1.4,-1.6,1.0);cfg.viewer.lookat=(.04,0.,.38);cfg.viewer.resolution=(1800,1800)
 env=ns['Humanoid6DofEnv'](cfg=cfg,render_mode='rgb_array');env.reset();ids=torch.tensor([0],device=env.device)
 env._reset_idx(ids);env._landing_task.reset(ids,state_indices=torch.tensor([0],device=env.device));env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.physics_dt)
 assert not env.robot.is_fixed_base
 stage=get_current_stage()
 import isaaclab.sim as sim_utils
 floor_cfg=sim_utils.PreviewSurfaceCfg(diffuse_color=(.18,.18,.18),roughness=1.0,metallic=0.0)
 floor_cfg.func('/World/ThesisFloorMaterial',floor_cfg)
 sim_utils.bind_visual_material('/World/ground','/World/ThesisFloorMaterial')
 # Directional lighting shows surface detail; original robot materials stay unchanged.
 for prim in stage.Traverse():
  if prim.IsA(UsdLux.DomeLight):UsdLux.DomeLight(prim).GetIntensityAttr().Set(120.)
 key=UsdLux.DistantLight.Define(stage,'/World/ThesisKeyLight');key.GetIntensityAttr().Set(1500.);key.GetAngleAttr().Set(.8)
 UsdGeom.Xformable(key.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-35.,25.,-30.))
 cfg.viewer.cam_prim_path='/World/ThesisCamera'
 camera=UsdGeom.Camera.Define(stage,cfg.viewer.cam_prim_path)
 camera.GetClippingRangeAttr().Set(Gf.Vec2f(.001,100.))
 # Determine the knee axis point from the actual parent body and authored joint frame.
 from humanoid_kinematics import quaternion_matrix
 joint=UsdPhysics.Joint(stage.GetPrimAtPath('/World/envs/env_0/HumanoidRobot/HumanoidRobot/joints/left_leg_joint18'))
 parent_name=joint.GetBody0Rel().GetTargets()[0].name
 index=list(env.robot.body_names).index(parent_name)
 q=env.robot.data.body_link_quat_w[0,index].cpu().numpy()
 rot=quaternion_matrix(Gf.Quatd(float(q[0]),Gf.Vec3d(*map(float,q[1:]))))
 pivot=env.robot.data.body_link_pos_w[0,index].cpu().numpy()+rot@np.array(joint.GetLocalPos0Attr().Get())
 target=pivot+np.array([0.,0.,.035])
 views={'left_knee_one_cover_oblique':target+np.array([.25,.85,.12]),'left_knee_one_cover_side':target+np.array([0.,.9,0.])}
 # Determine all bodies in the left-leg subtree from the approved USD joint graph.
 model='/World/envs/env_0/HumanoidRobot/HumanoidRobot'
 descendants={model+'/left_hip_motor_link'}
 changed=True
 while changed:
  changed=False
  for prim in stage.Traverse():
   if not prim.IsA(UsdPhysics.Joint):continue
   j=UsdPhysics.Joint(prim);p=j.GetBody0Rel().GetTargets();c=j.GetBody1Rel().GetTargets()
   if p and c and str(p[0]) in descendants and str(c[0]) not in descendants:
    descendants.add(str(c[0]));changed=True
 metadata={'source':'Actual Isaac Lab camera RGB render; no generative images or pixel retouching','model_usd':str(ns['USD_PATH']),'pose':'Static left-knee joint poses; other joints and root retained from bank state0; physics not stepped','joint':'left_leg_joint18','angle_reference':'Approved URDF zero; absolute joint angle, not an extra offset from initial pose','angles_deg':[0,30,60],'resolution':[1800,1800],'scope':'Simplified simulation hinge poses, not a demonstration of the real closed-link transmission','views':{}}
 for prim in stage.Traverse():
  if prim.HasAPI(UsdPhysics.RigidBodyAPI) and str(prim.GetPath()) not in descendants:UsdGeom.Imageable(prim).MakeInvisible()
 UsdGeom.Imageable(stage.GetPrimAtPath(model+'/RP_Thigh_cover2')).MakeInvisible()
 for retained in ['RP_Thigh_cover','Thigh_cover_connect','Thigh_Base_Cover']:
  assert UsdGeom.Imageable(stage.GetPrimAtPath(model+'/'+retained)).ComputeVisibility()!='invisible'
 knee_index=list(env.robot.joint_names).index('left_leg_joint18')
 original=env.robot.data.joint_pos.clone()
 env.render()
 for degrees in [0,30,60]:
  position=original.clone();position[:,knee_index]=np.deg2rad(degrees)
  env.robot.write_joint_state_to_sim(position,torch.zeros_like(position),env_ids=ids)
  env.robot.set_joint_position_target(position)
  env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.physics_dt)
  readback=float(env.robot.data.joint_pos[0,knee_index]);assert abs(readback-np.deg2rad(degrees))<1e-5
  for name,eye in views.items():
   transform=Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(0.,0.,1.)).GetInverse()
   xf=UsdGeom.Xformable(camera.GetPrim());xf.ClearXformOpOrder();xf.AddTransformOp().Set(transform)
   camera.GetProjectionAttr().Set('perspective');camera.GetHorizontalApertureAttr().Set(36.0);camera.GetVerticalApertureAttr().Set(36.0);camera.GetFocalLengthAttr().Set(85.0)
   for _ in range(35):env.sim.render()
   rgb=env.render(recompute=True);assert rgb is not None and rgb.shape[:2]==(1800,1800)
   path=OUT/f'isaaclab_left_knee_{degrees:02d}deg_{name.rsplit("_",1)[-1]}.png'
   Image.fromarray(rgb).save(path,dpi=(300,300))
   metadata['views'][path.stem]={'file':path.name,'angle_deg':degrees,'readback_joint_rad':readback,'hidden_sideplate_names':['RP_Thigh_cover2'],'retained_sideplate_names':['RP_Thigh_cover','Thigh_cover_connect','Thigh_Base_Cover'],'eye':eye.tolist(),'target':target.tolist(),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
   print('CAPTURED',degrees,name,path,flush=True)
 (OUT/'capture_metadata.json').write_text(json.dumps(metadata,indent=2))
 env.close()
except Exception:traceback.print_exc();raise
finally:app.close()
