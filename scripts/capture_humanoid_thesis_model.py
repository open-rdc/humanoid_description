"""Capture genuine Isaac Lab RGB renders of the approved v35 robot, no learning."""
from pathlib import Path
import sys,runpy,json,traceback,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'records/thesis_model_images_20261224';OUT.mkdir(exist_ok=True)
CHECKPOINT=ROOT/'logs/rsl_rl/humanoid_6dof_g1_walk_v35_recovery_refine_plusx/2026-12-05_13-18-16_073821/model_1250.pt'
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--checkpoint',str(CHECKPOINT),'--num_envs','1','--headless','--enable_cameras','--device','cuda:0','--play','--play_steps','1','--kit_args=--/renderer/multiGpu/enabled=false --/renderer/activeGpu=0']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='thesis_model_capture');app=ns['simulation_app']
import torch
from PIL import Image
from pxr import UsdGeom,UsdLux,Gf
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
 # Lighting and camera only; original robot geometry/materials remain intact.
 fill=UsdLux.DomeLight.Define(stage,'/World/ThesisFillLight');fill.GetIntensityAttr().Set(100.);fill.GetColorAttr().Set(Gf.Vec3f(1.,1.,1.))
 cfg.viewer.cam_prim_path='/World/ThesisCamera'
 camera=UsdGeom.Camera.Define(stage,cfg.viewer.cam_prim_path);camera.GetProjectionAttr().Set('perspective');camera.GetHorizontalApertureAttr().Set(36.0);camera.GetVerticalApertureAttr().Set(36.0);camera.GetFocalLengthAttr().Set(70.0)
 metadata={'source':'Actual Isaac Lab RGB renderer, no generative imagery or pixel retouching','checkpoint':str(CHECKPOINT.relative_to(ROOT)),'model_usd':str(ns['USD_PATH']),'state_index':0,'pose':'Original grounded evaluation bank state0, captured without advancing physics; static visualization, not evidence of unsupported standing','resolution':[1800,1800],'projection':'perspective','focal_length_mm':70.0,'camera_path':'/World/ThesisCamera','front_axis':'+X','views':{}}
 target=np.array([.04,0.,.37]);views={'oblique':target+np.array([1.4,-1.6,.65]),'front':target+np.array([2.0,0.,.0]),'side':target+np.array([0.,-2.,0.]),'rear':target+np.array([-2.,0.,0.])}
 env.render()
 for name,eye in views.items():
  transform=Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(0.,0.,1.)).GetInverse()
  xf=UsdGeom.Xformable(camera.GetPrim());xf.ClearXformOpOrder();xf.AddTransformOp().Set(transform)
  camera.GetProjectionAttr().Set('perspective');camera.GetHorizontalApertureAttr().Set(36.0);camera.GetVerticalApertureAttr().Set(36.0);camera.GetFocalLengthAttr().Set(70.0)
  for _ in range(35):env.sim.render()
  rgb=env.render(recompute=True);assert rgb is not None and rgb.shape[:2]==(1800,1800)
  assert float(np.asarray(rgb).std())>1.,'Blank render'
  path=OUT/f'isaaclab_model_{name}.png';Image.fromarray(rgb).save(path,dpi=(300,300));metadata['views'][name]={'file':path.name,'eye':eye.tolist(),'target':target.tolist(),'actual_focal_length':float(camera.GetFocalLengthAttr().Get()),'actual_horizontal_aperture':float(camera.GetHorizontalApertureAttr().Get()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()};print('CAPTURED',name,path,flush=True)
 (OUT/'capture_metadata.json').write_text(json.dumps(metadata,indent=2))
 env.close()
except Exception:traceback.print_exc();raise
finally:app.close()
