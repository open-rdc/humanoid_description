"""Record v26 from original grounded start 3, real-time side view, no learning."""
from pathlib import Path
import sys,runpy,json,traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/diagnostics/v26_tracking';OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','sustain','--straight_walk','--num_envs','1','--headless','--enable_cameras','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/v26_record_unused.json','--kit_args=--/renderer/multiGpu/enabled=false --/renderer/activeGpu=1']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='v26_recording');app=ns['simulation_app']
import torch
import imageio.v2 as imageio
from PIL import Image,ImageDraw
from pxr import UsdGeom
from isaaclab.sim.utils import get_current_stage
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=1;cfg.sim.device='cuda:1';cfg.seed=42;cfg.episode_length_s=30.;cfg.target_forward_velocity=0.;cfg.action_scale=(.6,.6,.25,.25,.25,.25);cfg.march_clearance_m=.01
 cfg.viewer.eye=(.15,-1.1,.35);cfg.viewer.lookat=(.15,0.,.35);cfg.viewer.resolution=(800,720)
 class MeasuredEnv(ns['Humanoid6DofEnv']):
  def _get_dones(self):
   result=super()._get_dones();h=self._episode_heading;lat=torch.stack((-h[:,1],h[:,0],torch.zeros_like(h[:,0])),1)
   self._eval_snapshot['lateral_distance_m']=((self.robot.data.root_pos_w-self._episode_start_pos)*lat).sum(1)
   return result
 env=MeasuredEnv(cfg=cfg,render_mode='rgb_array');wrapped=ns['RslRlVecEnvWrapper'](env);runner=ns['OnPolicyRunner'](wrapped,ns['create_runner_cfg'](),log_dir=None,device=env.device)
 from humanoid_loadshift_task import configure_loadshift_policy
 configure_loadshift_policy(runner);source=ROOT/'logs/rsl_rl/humanoid_6dof_g1_walk_v26_straight_plusx/2026-11-27_06-36-57_717533/model_1499.pt';runner.load(str(source),load_optimizer=False,map_location=env.device);policy=runner.get_inference_policy(device=env.device)
 stage=get_current_stage();camera=UsdGeom.Camera(stage.GetPrimAtPath(cfg.viewer.cam_prim_path));camera.GetProjectionAttr().Set('orthographic');camera.GetHorizontalApertureAttr().Set(10.);camera.GetVerticalApertureAttr().Set(9.)
 ids=torch.tensor([0],device=env.device);env._reset_idx(ids);env._landing_task.reset(ids,state_indices=torch.tensor([3],device=env.device));env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.physics_dt)
 obs=wrapped.get_observations();env.render()
 for _ in range(5):env.sim.render()
 metadata={'scope':'Final v26 trained actor. Original grounded start3, single environment, 30s limit. Real-time playback, 30fps (60Hz physics control sampled every two steps). No external support; tracking orthographic side camera, +X right. All scalar samples include the pre-reset terminal sample. One case, not all-start success rate.','checkpoint':str(source.relative_to(ROOT)),'state_index':3,'samples':[]}
 picks=[];writer=imageio.get_writer(str(OUT/'tracking_side_view.mp4'),fps=30,macro_block_size=2)
 try:
  for step in range(env.max_episode_length+1):
   with torch.no_grad():action=policy(obs)
   obs,reward,done,_=wrapped.step(action)
   snap={k:float(v[0]) for k,v in env._eval_snapshot.items() if v.ndim==1};metadata['samples'].append({'time_s':(step+1)/60,**snap})
   assert not env.robot.permanent_wrench_composer.active and not env.robot.is_fixed_base
   if done.item():break
   if step%2:continue
   root=env.robot.data.root_pos_w[0].detach().cpu().numpy();base=root*np.array([1.,1.,0.]);env.sim.set_camera_view(base+np.array([.12,-1.1,.35]),base+np.array([.12,0.,.35]));env.sim.render();rgb=env.render(recompute=True)
   img=Image.fromarray(rgb);draw=ImageDraw.Draw(img);draw.rectangle((8,8,690,53),fill='white');draw.text((15,14),f'v26 | t={(step+1)/60:.2f}s | loaded steps={int(snap["continue_count"])} | +X={snap["forward_distance_m"]:.2f}m | lateral={snap["lateral_distance_m"]:.2f}m',fill='black');draw.text((15,33),'Real-time playback | tracking side camera | no external support',fill='black');writer.append_data(np.asarray(img))
   if step%150==0:picks.append(img.resize((400,360)))
   if step%300==0:print('RECORDING',round((step+1)/60,2),'s',flush=True)
 finally:writer.close()
 last=metadata['samples'][-1];metadata['result']={'duration_s':last['time_s'],'loaded_steps':last['continue_count'],'forward_m':last['forward_distance_m'],'lateral_m':last['lateral_distance_m'],'timeout':bool(last['timeout']),'height_fail':bool(last['height_fail']),'tilt_fail':bool(last['tilt_fail']),'knee_fail':bool(last['knee_fail'])}
 (OUT/'metadata.json').write_text(json.dumps(metadata,indent=2))
 if picks:
  sheet=Image.new('RGB',(1600,360*((len(picks)+3)//4)))
  for j,img in enumerate(picks):sheet.paste(img,((j%4)*400,(j//4)*360))
  sheet.save(OUT/'frames.jpg')
 print('V26 VIDEO SAVED',metadata['result'],flush=True);env.close()
except Exception:traceback.print_exc();raise
finally:app.close()
