"""Capture the real64-env Isaac Lab training layout, without learning or stepping physics."""
from pathlib import Path
import sys,runpy,json,hashlib,traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'records/thesis_parallel_environment_20261224';OUT.mkdir(exist_ok=True)
CHECKPOINT=ROOT/'logs/rsl_rl/humanoid_6dof_g1_walk_v35_recovery_refine_plusx/2026-12-05_13-18-16_073821/model_1250.pt'
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--checkpoint',str(CHECKPOINT),'--num_envs','64','--headless','--enable_cameras','--device','cuda:0','--play','--play_steps','1','--kit_args=--/renderer/multiGpu/enabled=false --/renderer/activeGpu=0']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='parallel_environment_capture');app=ns['simulation_app']
import torch
from PIL import Image
from pxr import UsdGeom,UsdLux,Gf
from isaaclab.sim.utils import get_current_stage
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=64;cfg.sim.device='cuda:0';cfg.seed=42;cfg.episode_length_s=120.;cfg.target_forward_velocity=0.;cfg.action_scale=(.6,.6,.25,.25,.25,.25);cfg.march_clearance_m=.01
 cfg.viewer.resolution=(3840,2160)
 env=ns['Humanoid6DofEnv'](cfg=cfg,render_mode='rgb_array');env.reset()
 env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.physics_dt)
 assert env.num_envs==64 and not env.robot.is_fixed_base
 origins=env.scene.env_origins.detach().cpu().numpy();stage=get_current_stage()
 for prim in stage.Traverse():
  if prim.IsA(UsdLux.DomeLight):UsdLux.DomeLight(prim).GetIntensityAttr().Set(250.)
 key=UsdLux.DistantLight.Define(stage,'/World/ThesisKeyLight');key.GetIntensityAttr().Set(1500.);key.GetAngleAttr().Set(1.)
 UsdGeom.Xformable(key.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-35.,25.,-30.))
 cfg.viewer.cam_prim_path='/World/ThesisParallelCamera'
 camera=UsdGeom.Camera.Define(stage,cfg.viewer.cam_prim_path)
 camera.GetProjectionAttr().Set('perspective');camera.GetHorizontalApertureAttr().Set(36.);camera.GetVerticalApertureAttr().Set(20.25);camera.GetFocalLengthAttr().Set(50.);camera.GetClippingRangeAttr().Set(Gf.Vec2f(.01,1000.))
 center=origins.mean(0)+np.array([0.,0.,.35]);near=np.array([origins[:,0].max()-4.5,origins[:,1].min()+4.5,.35])
 views={'parallel_64_overview_grid':(center+np.array([34.,-42.,36.]),center),'parallel_environments_close_grid':(near+np.array([12.,-16.,12.]),near),'parallel_64_overview_plain':(center+np.array([34.,-42.,36.]),center)}
 meta={'source':'Actual Isaac Lab RGB render, not AI-generated','model_usd':str(ns['USD_PATH']),'num_envs':64,'env_spacing_m':cfg.scene.env_spacing,'env_origins_m':origins.tolist(),'initial_state_indices':env._landing_task.indices.detach().cpu().tolist(),'reset_task_class':type(env._landing_task).__name__,'resolution':[3840,2160],'scope':'Static visualization of actual training configuration with64 clones on the same flat ground; no learning and no physics steps during capture. No external support or fixed base. Camera and lighting for illustration. Plain variant changes only ground visual material.','views':{}}
 env.render()
 for name,(eye,target) in views.items():
  if name.endswith('_plain'):
   import isaaclab.sim as sim_utils
   mat=sim_utils.PreviewSurfaceCfg(diffuse_color=(.24,.24,.24),roughness=1.,metallic=0.)
   mat.func('/World/ThesisPlainFloor',mat);sim_utils.bind_visual_material('/World/ground','/World/ThesisPlainFloor')
  transform=Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(0.,0.,1.)).GetInverse()
  xf=UsdGeom.Xformable(camera.GetPrim());xf.ClearXformOpOrder();xf.AddTransformOp().Set(transform)
  for _ in range(30):env.sim.render()
  rgb=env.render(recompute=True);assert rgb is not None and rgb.shape[:2]==(2160,3840) and np.asarray(rgb).std()>1
  path=OUT/(name+'.png');Image.fromarray(rgb).save(path,dpi=(300,300))
  meta['views'][name]={'file':path.name,'eye_m':eye.tolist(),'target_m':target.tolist(),'visible_scope':'all64 environments' if 'overview' in name else 'closer view of a portion of the64 environments','sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
  print('CAPTURED',name,flush=True)
 (OUT/'capture_metadata.json').write_text(json.dumps(meta,indent=2))
 env.close()
except Exception:traceback.print_exc();raise
finally:app.close()
