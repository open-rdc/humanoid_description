"""Observe v23 beyond its two-step count cap without changing policy/control."""
from pathlib import Path
import sys,json,runpy,traceback,copy
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/diagnostics/v23_extended_steps';OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','fourstep','--num_envs','1','--headless','--enable_cameras','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/three_steps_unused.json','--kit_args=--/renderer/multiGpu/enabled=false --/renderer/activeGpu=1']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='v23_extended_steps_environment');app=ns['simulation_app']
import torch
from humanoid_loadshift_task import configure_loadshift_policy
from humanoid_two_step_task import forward_touchdown_candidates
report={'foot_motion_definition':'Alternating recontact after >=50ms air, peak clearance>=2mm and absolute foot X displacement>=1cm while safe; may include backward motion and does not prove receiving load.','scope':'Final deterministic v23, all16 original grounded starts, same control and original physical/success/time termination. A shadow observer counts loaded alternating steps beyond4 but never supplies policy observations, motor commands, rewards or termination. A successful four-step episode still ends normally and is censored for fifth-step evaluation.','episodes':[]}
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=16;cfg.sim.device='cuda:1';cfg.seed=42;cfg.episode_length_s=6.;cfg.target_forward_velocity=0.;cfg.action_scale=(.6,.6,.25,.25,.25,.25);cfg.march_clearance_m=.01
 cfg.viewer.resolution=(800,720)
 env=ns['Humanoid6DofEnv'](cfg=cfg,render_mode='rgb_array');env.reset();ids=torch.arange(16,device=env.device);task=env._landing_task
 wrapped=ns['RslRlVecEnvWrapper'](env);runner=ns['OnPolicyRunner'](wrapped,ns['create_runner_cfg'](),log_dir=None,device=env.device);configure_loadshift_policy(runner)
 source=ROOT/'logs/rsl_rl/humanoid_6dof_g1_walk_v23_fourstep_plusx/2026-11-26_04-44-03_207048/model_1499.pt'
 runner.load(str(source),load_optimizer=False,map_location=env.device);policy=runner.get_inference_policy(device=env.device)
 import imageio.v2 as imageio
 from PIL import Image,ImageDraw
 from pxr import UsdGeom,Gf,Vt
 from isaaclab.sim.utils import get_current_stage
 target_index=10;origin=env.scene.env_origins[target_index].cpu().numpy()
 env.sim.set_camera_view(origin+np.array([.15,-1.1,.35]),origin+np.array([.15,0.,.35]))
 stage=get_current_stage();camera=UsdGeom.Camera(stage.GetPrimAtPath(cfg.viewer.cam_prim_path));camera.GetProjectionAttr().Set('orthographic');camera.GetHorizontalApertureAttr().Set(10.);camera.GetVerticalApertureAttr().Set(9.)
 sphere=UsdGeom.Sphere.Define(stage,'/World/DiagnosticCOM');sphere.CreateRadiusAttr(.006);sphere.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(1.,.03,.03)]));marker=UsdGeom.Xformable(sphere).AddTranslateOp()
 env.render()
 for _ in range(6):env.sim.render()
 frames=[];frame_info=[]
 env._reset_idx(ids);task.reset(ids,state_indices=ids);env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.physics_dt)
 shadow=copy.copy(task)
 for name,value in vars(task).items():
  if isinstance(value,torch.Tensor):setattr(shadow,name,value.clone())
 shadow.max_steps=100
 assert shadow.step_count.data_ptr()!=task.step_count.data_ptr() and shadow.previous_contact.data_ptr()!=task.previous_contact.data_ptr()
 obs=wrapped.get_observations();active=np.ones(16,dtype=bool);rows=[[] for _ in range(16)];events=[[] for _ in range(16)];touches=[[] for _ in range(16)];motions=[[] for _ in range(16)];last_motion=torch.full((16,),-1,device=env.device);last_raw=torch.full((16,),-1,device=env.device)
 for step in range(360):
  with torch.no_grad():action=policy(obs)
  obs,reward,done,_=wrapped.step(action)
  assert torch.isfinite(obs['policy']).all() and torch.isfinite(reward).all() and not env.robot.permanent_wrench_composer.active
  snap=env._eval_snapshot;d=env.robot.data;live=torch.tensor(active,device=env.device)&~done.bool()
  before_contact=shadow.previous_contact.clone();before_air=shadow.air.clone();real_count=task.step_count.clone();real_goal=task.goal.clone();motor=env._joint_targets.clone();effort=env._nominal_effort.clone()
  shadow.update_events()
  torch.testing.assert_close(task.step_count,real_count);torch.testing.assert_close(task.goal,real_goal);torch.testing.assert_close(env._joint_targets,motor);torch.testing.assert_close(env._nominal_effort,effort)
  contact=env._foot_contact;feet=(shadow.foot_centers()*env._episode_heading[:,None]).sum(2);body=(d.root_pos_w*env._episode_heading).sum(1)
  safe=(-d.projected_gravity_b[:,2]>.9063078)&(d.root_pos_w[:,2]-env.scene.env_origins[:,2]>.26)&~env._physical_fall_mask
  raw=forward_touchdown_candidates(~before_contact&contact,before_air,shadow.peak_clearance,shadow.supported_air,shadow.stance_slip,feet-shadow.foot_origin,body[:,None]-shadow.body_origin,feet-feet.flip(1),last_raw,safe)
  for i in range(16):
   if not active[i]:continue
   row={'time_s':(step+1)/60,'height_m':float(snap['height_m'][i]),'tilt_deg':float(snap['tilt_deg'][i]),'forward_distance_m':float(snap['forward_distance_m'][i]),'task_count':int(snap['twostep_count'][i]),'task_success':bool(snap['twostep_success_event'][i]),'done':bool(done[i])}
   if live[i]:
    row['observed_loaded_steps']=int(shadow.step_count[i])
    for side in (0,1):
     if raw[i,side]:
      touches[i].append({'time_s':(step+1)/60,'side':side,'foot_advance_m':float(feet[i,side]-shadow.foot_origin[i,side]),'body_advance_m':float(body[i]-shadow.body_origin[i,side])});last_raw[i]=side
    for side in (0,1):
     advance=float(feet[i,side]-shadow.foot_origin[i,side])
     if (~before_contact[i,side]&contact[i,side]) and before_air[i,side]>=.05-1e-6 and shadow.peak_clearance[i,side]>=.002 and abs(advance)>=.01 and safe[i] and last_motion[i]!=side:
      motions[i].append({'time_s':(step+1)/60,'side':side,'foot_advance_m':advance,'body_advance_m':float(body[i]-shadow.body_origin[i,side]),'peak_clearance_m':float(shadow.peak_clearance[i,side])});last_motion[i]=side
    if shadow.loaded_step_event[i]:events[i].append({'time_s':(step+1)/60,'side':int(shadow.landed_side[i]),'count':int(shadow.step_count[i]),'receiving_hold_s':float(shadow.pending_hold[i]),'height_m':row['height_m'],'tilt_deg':row['tilt_deg']})
   rows[i].append(row)
  if live[target_index]:
   com=(d.body_com_pos_w*env._body_mass_weights).sum(1)[target_index].cpu().numpy();marker.Set(Gf.Vec3d(float(com[0]),float(origin[1]-.35),float(com[2])))
   env.sim.render();img=Image.fromarray(env.render(recompute=True));draw=ImageDraw.Draw(img);draw.rectangle((8,8,790,55),fill='white');draw.text((15,14),f'v23 | state10 | t={(step+1)/60:.3f}s | loaded steps: {int(shadow.step_count[target_index])}',fill='black');draw.text((15,34),'Red dot: whole-body COM | 4x slow | +X right',fill='black');frames.append(np.asarray(img));frame_info.append({'time_s':(step+1)/60,'loaded_steps':int(shadow.step_count[target_index])})
  active &= ~done.cpu().numpy().astype(bool)
  if not active.any():break
 for i,samples in enumerate(rows):
  max_loaded=max([x.get('observed_loaded_steps',0) for x in samples]+[samples[-1]['task_count']])
  report['episodes'].append({'state_index':i,'duration_s':len(samples)/60,'loaded_alternating_steps':max_loaded,'forward_alternating_touches':len(touches[i]),'alternating_foot_motions':len(motions[i]),'foot_motions':motions[i],'max_safe_forward_m':max((x['forward_distance_m'] for x in samples if x['height_m']>.26 and x['tilt_deg']<25),default=0),'task_success':samples[-1]['task_success'],'loaded_events':events[i],'forward_touches':touches[i],'samples':samples})
 ranked=sorted(report['episodes'],key=lambda e:(e['loaded_alternating_steps'],e['forward_alternating_touches'],e['max_safe_forward_m']),reverse=True)
 report['ranking']=[{k:e[k] for k in ('state_index','duration_s','loaded_alternating_steps','forward_alternating_touches','alternating_foot_motions','max_safe_forward_m','task_success')} for e in ranked]
 report['summary']={'episodes':16,'five_motion_cases':sum(e['alternating_foot_motions']>=5 for e in ranked),'max_foot_motions':max(e['alternating_foot_motions'] for e in ranked),'five_loaded_step_cases':sum(e['loaded_alternating_steps']>=5 for e in ranked),'five_forward_touch_cases':sum(e['forward_alternating_touches']>=5 for e in ranked),'four_step_success_cases':sum(e['task_success'] for e in ranked),'best_state':ranked[0]['state_index']}
 if frames:
  imageio.mimwrite(str(OUT/'state10_replay.mp4'),frames+[frames[-1]]*15,fps=15,macro_block_size=2)
  picks=np.linspace(0,len(frames)-1,8).astype(int);sheet=Image.new('RGB',(1600,720))
  for j,index in enumerate(picks):sheet.paste(Image.fromarray(frames[index]).resize((400,360)),((j%4)*400,(j//4)*360))
  sheet.save(OUT/'state10_replay_frames.jpg');(OUT/'state10_replay_frame_data.json').write_text(json.dumps(frame_info,indent=2));print('STATE10 REPLAY VIDEO SAVED',OUT/'state10_replay.mp4',flush=True)
 (OUT/'rendered_report.json').write_text(json.dumps(report,indent=2));print('EXTENDED STEP SUMMARY',json.dumps(report['summary']),flush=True)
 for x in report['ranking'][:5]:print('EXTENDED STEP CASE',json.dumps(x),flush=True)
 env.close()
except Exception:traceback.print_exc();raise
finally:app.close()
