"""Offscreen v24 side-view evidence: red dot is projected whole-body COM.

A visual-only sphere is shifted in camera depth for visibility. Orthographic
projection preserves its measured X/Z position. No collision or rigid body API
is attached to the sphere, so it cannot exert a force on the robot.
"""
from pathlib import Path
import sys,json,runpy,traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/diagnostics/v24_steps';OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','sustain','--num_envs','1','--headless','--enable_cameras','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/side_com_unused.json','--kit_args=--/renderer/multiGpu/enabled=false --/renderer/activeGpu=1']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='side_view_environment');app=ns['simulation_app']
import torch
import imageio.v2 as imageio
from PIL import Image,ImageDraw
from pxr import UsdGeom,Gf,Vt
from isaaclab.sim.utils import get_current_stage
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=1;cfg.sim.device='cuda:1';cfg.seed=42;cfg.episode_length_s=6.;cfg.target_forward_velocity=0.;cfg.action_scale=(.6,.6,.25,.25,.25,.25);cfg.march_clearance_m=.01
 cfg.viewer.eye=(.15,-1.1,.35);cfg.viewer.lookat=(.15,0.,.35);cfg.viewer.resolution=(800,720)
 env=ns['Humanoid6DofEnv'](cfg=cfg,render_mode='rgb_array');env.reset();wrapped=ns['RslRlVecEnvWrapper'](env)
 runner=ns['OnPolicyRunner'](wrapped,ns['create_runner_cfg'](),log_dir=None,device=env.device)
 source=ROOT/'logs/rsl_rl/humanoid_6dof_g1_walk_v24_sustain_plusx/2026-11-26_14-07-41_782895/model_1499.pt'
 from humanoid_loadshift_task import configure_loadshift_policy
 configure_loadshift_policy(runner)
 runner.load(str(source),load_optimizer=False,map_location=env.device);policy=runner.get_inference_policy(device=env.device)
 stage=get_current_stage();camera=UsdGeom.Camera(stage.GetPrimAtPath(cfg.viewer.cam_prim_path));camera.GetProjectionAttr().Set('orthographic');camera.GetHorizontalApertureAttr().Set(10.0);camera.GetVerticalApertureAttr().Set(9.0)
 sphere=UsdGeom.Sphere.Define(stage,'/World/DiagnosticCOM');sphere.CreateRadiusAttr(.006);sphere.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(1.,.03,.03)]));op=UsdGeom.Xformable(sphere).AddTranslateOp()
 frames=[];metadata={'scope':'Measured final v24 actor, two original grounded starts. Orthographic side view (+X right), two-step walking curriculum, not sustained walking. Red dot is whole-body COM (visual-only marker). Playback is 4x slow motion.','frames':[],'episode_endings':[]}
 ids=torch.tensor([0],device=env.device)
 for state in (3,):
  env._reset_idx(ids);env._landing_task.reset(ids,state_indices=torch.tensor([state],device=env.device));env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.physics_dt)
  obs=wrapped.get_observations();env.render()
  for _ in range(5):env.sim.render()
  for step in range(360):
   with torch.no_grad():action=policy(obs)
   obs,reward,done,_=wrapped.step(action)
   if done.item():
    metadata['episode_endings'].append({'state_index':state,'time_s':(step+1)/60,'snapshot':{k:float(v[0]) for k,v in env._eval_snapshot.items() if v.ndim==1}})
    break
   com=(env.robot.data.body_com_pos_w*env._body_mass_weights).sum(1)[0].detach().cpu().numpy();op.Set(Gf.Vec3d(float(com[0]),-.35,float(com[2])))
   assert not env.robot.permanent_wrench_composer.active
   root=env.robot.data.root_pos_w[0].detach().cpu().numpy()
   env.sim.set_camera_view(root*__import__('numpy').array([1.,1.,0.])+__import__('numpy').array([.12,-1.1,.35]),root*__import__('numpy').array([1.,1.,0.])+__import__('numpy').array([.12,0.,.35]))
   op.Set(Gf.Vec3d(float(com[0]),float(root[1]-.35),float(com[2])))
   env.sim.render();rgb=env.render(recompute=True)
   img=Image.fromarray(rgb);draw=ImageDraw.Draw(img);draw.rectangle((8,8,510,52),fill='white');draw.text((15,14),f'v24 | t={(step+1)/60:.2f}s | steps={int(env._eval_snapshot["continue_count"][0])} | forward={float(env._eval_snapshot["forward_distance_m"][0]):.2f}m',fill='black');draw.text((15,32),'Red dot: whole-body COM | 4x slow motion',fill='black')
   frames.append(np.asarray(img));metadata['frames'].append({'state_index':state,'time_s':(step+1)/60,'com_world_m':com.tolist(),
    'snapshot':{k:float(v[0]) for k,v in env._eval_snapshot.items() if v.ndim==1}})
  # Briefly hold last valid frame to separate cases, without changing physics.
  frames.extend([frames[-1]]*10)
 assert frames and np.mean(np.std(np.stack(frames[:3]),axis=(1,2)))>1,'Empty render'
 imageio.mimwrite(str(OUT/'tracking_side_view.mp4'),frames,fps=15,macro_block_size=2)
 picks=np.linspace(0,len(frames)-1,8).astype(int);sheet=Image.new('RGB',(1600,720))
 for j,index in enumerate(picks):sheet.paste(Image.fromarray(frames[index]).resize((400,360)),((j%4)*400,(j//4)*360))
 sheet.save(OUT/'tracking_side_view_frames.jpg');(OUT/'tracking_side_view_metadata.json').write_text(json.dumps(metadata,indent=2));print('SELECTED STEP VIDEO SAVED',OUT/'tracking_side_view.mp4',flush=True)
 env.close()
except Exception:traceback.print_exc();raise
finally:app.close()
