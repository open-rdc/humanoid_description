"""Determine world-forward versus robot-lateral falls before auto-reset."""
from pathlib import Path
import sys,json,runpy,traceback,math
import numpy as np
ROOT=Path(__file__).resolve().parents[1];VERSION=sys.argv[1] if len(sys.argv)>1 else 'v16'
if VERSION not in ('v16','v17'):raise ValueError('Choose v16 or v17')
PROFILE='transfer' if VERSION=='v17' else 'catch'
OUT=ROOT/('logs/diagnostics/'+VERSION+'_fall_direction');OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile',PROFILE,'--num_envs','1','--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/fall_direction_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='fall_direction_environment');app=ns['simulation_app']
import torch
from isaaclab.utils.math import quat_apply
class DirectionEnv(ns['Humanoid6DofEnv']):
 def _get_dones(self):
  result=super()._get_dones();d=self.robot.data;heading=self._episode_heading
  lateral=torch.stack((-heading[:,1],heading[:,0],torch.zeros(self.num_envs,device=self.device)),1)
  delta=d.root_pos_w-self._episode_start_pos
  up=torch.zeros(self.num_envs,3,device=self.device);up[:,2]=1;up=quat_apply(d.root_quat_w,up)
  self._eval_snapshot.update(lateral_distance_m=(delta*lateral).sum(1),
    lean_forward_deg=torch.rad2deg(torch.atan2((up*heading).sum(1),up[:,2])),
    lean_left_deg=torch.rad2deg(torch.atan2((up*lateral).sum(1),up[:,2])),
    roll_rate_rad_s=d.root_ang_vel_b[:,0].clone(),root_vertical_velocity_m_s=d.root_lin_vel_w[:,2].clone())
  return result
report={'scope':'Noiseless final v16 policy, 16 original grounded starts, no model/control/reward changes. World +X is screen right in the fixed side camera. Positive lateral is robot left, not screen right.','episodes':[]}
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=16;cfg.sim.device='cuda:1';cfg.seed=42;cfg.episode_length_s=4;cfg.target_forward_velocity=.05;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01
 env=DirectionEnv(cfg=cfg);env.reset();ids=torch.arange(16,device=env.device)
 wrapped=ns['RslRlVecEnvWrapper'](env);runner=ns['OnPolicyRunner'](wrapped,ns['create_runner_cfg'](),log_dir=None,device=env.device)
 checkpoint=ROOT/'logs/rsl_rl/humanoid_6dof_g1_walk_v16_catch_plusx/2026-11-23_15-13-25_579948/model_1499.pt'
 if VERSION=='v17':checkpoint=ROOT/'logs/rsl_rl/humanoid_6dof_g1_walk_v17_transfer_plusx/2026-11-24_03-07-02_353800/model_1499.pt'
 report['actor_version']=VERSION
 runner.load(str(checkpoint),load_optimizer=False,map_location=env.device);policy=runner.get_inference_policy(device=env.device)
 env._reset_idx(ids);env._landing_task.reset(ids,state_indices=ids);env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.physics_dt);obs=wrapped.get_observations()
 active=np.ones(16,dtype=bool);rows=[[] for _ in range(16)]
 for step in range(240):
  with torch.no_grad():actions=policy(obs)
  obs,reward,done,_=wrapped.step(actions)
  keys=['episode_step','forward_distance_m','lateral_distance_m','lean_forward_deg','lean_left_deg','tilt_deg','height_m','knee_fail','height_fail','tilt_fail','completed_steps','forward_completed_steps','landing_goal_side','root_forward_velocity_m_s','root_pitch_rate_rad_s','roll_rate_rad_s','clipped_action_fraction']+[f'foot/{i}/{k}' for i in (0,1) for k in ('contact','normal_force_z_n','slip_m_s','exact_sole_height_m')]
  keys+=['root_vertical_velocity_m_s']+[f'joint/{name}/{field}' for name in ns['CONTROLLED_JOINTS'] for field in ('position_rad','target_rad','velocity_rad_s','torque_nm','torque_limit_nm')]
  if VERSION=='v17':keys+=['transfer_pending','transfer_hold_s','transfer_load_ready','transfer_confirmed_event','transfer_receiving_side']
  values=torch.stack([env._eval_snapshot[k].float() for k in keys],1).cpu().numpy();ends=done.cpu().numpy().astype(bool)
  for i in range(16):
   if active[i]:rows[i].append(dict(zip(keys,values[i].tolist())))
  active &= ~ends
  if not active.any():break
 for i,samples in enumerate(rows):
  last=samples[-1];forward=last['lean_forward_deg'];left=last['lean_left_deg']
  direction=('forward' if forward>0 else 'backward') if abs(forward)>=abs(left) else ('left' if left>0 else 'right')
  report['episodes'].append({'state_index':i,'initial_goal_side':env._landing_task.bank['states'][i]['goal_swing_side'],'duration_s':len(samples)/60,'completed_steps':last['completed_steps'],'forward_steps':last['forward_completed_steps'],'failure_reasons':[k for k in ('height_fail','tilt_fail','knee_fail') if last[k]],'dominant_lean_at_end':direction,'final_forward_m':last['forward_distance_m'],'final_lateral_m':last['lateral_distance_m'],'final_lean_forward_deg':forward,'final_lean_left_deg':left,'samples':samples})
 from collections import Counter
 report['summary']={'episodes':16,'fall_direction_counts':dict(Counter(e['dominant_lean_at_end'] for e in report['episodes'])),'failure_reasons':dict(Counter(k for e in report['episodes'] for k in e['failure_reasons'])),'mean_duration_s':float(np.mean([e['duration_s'] for e in report['episodes']])),'mean_completed_steps':float(np.mean([e['completed_steps'] for e in report['episodes']])),'mean_final_lean_forward_deg':float(np.mean([e['final_lean_forward_deg'] for e in report['episodes']])),'mean_abs_final_lateral_m':float(np.mean([abs(e['final_lateral_m']) for e in report['episodes']]))}
 (OUT/'report.json').write_text(json.dumps(report,indent=2));print('FALL DIRECTION',json.dumps(report['summary']),flush=True);env.close()
except Exception:
 traceback.print_exc();raise
finally:app.close()
