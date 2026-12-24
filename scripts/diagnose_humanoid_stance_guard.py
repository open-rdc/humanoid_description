"""Matched no-guard / 23deg / 20deg loaded-knee target tests of v17."""
from pathlib import Path
import sys,json,runpy,traceback,math
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/diagnostics/stance_guard';OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','transfer','--num_envs','1','--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/stance_guard_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='stance_guard_environment');app=ns['simulation_app']
import torch
from humanoid_stance_guard import guard_stance_targets
entries=[(cap,i) for cap in (None,23,20) for i in range(16)];n=len(entries)
class GuardEnv(ns['Humanoid6DofEnv']):
 def _pre_physics_step(self,actions):
  previous=self._joint_targets.clone();super()._pre_physics_step(actions)
  if hasattr(self,'test_caps'):
   loads=torch.stack([s.data.force_matrix_w[:,0,0,2].clamp(min=0) for s in self._foot_sensors],1)
   self.test_loads.lerp_(loads,.25)
   guarded,_=guard_stance_targets(self._joint_targets,self.test_loads,self.test_weight,self.test_knees,self.test_caps,self.step_dt,self.cfg.max_target_speed,previous)
   self._joint_targets.copy_(guarded)
report={'scope':'Same noiseless v17 policy and 16 starts per cap. Only loaded-knee position targets are guarded, with original slew/soft limits, gains and 7.5Nm cap. This is not retraining.','cases':[]}
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=n;cfg.sim.device='cuda:1';cfg.seed=42;cfg.episode_length_s=4;cfg.target_forward_velocity=.05;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01
 env=GuardEnv(cfg=cfg);env.reset();wrapped=ns['RslRlVecEnvWrapper'](env);runner=ns['OnPolicyRunner'](wrapped,ns['create_runner_cfg'](),log_dir=None,device=env.device)
 checkpoint=ROOT/'logs/rsl_rl/humanoid_6dof_g1_walk_v17_transfer_plusx/2026-11-24_03-07-02_353800/model_1499.pt'
 runner.load(str(checkpoint),load_optimizer=False,map_location=env.device);policy=runner.get_inference_policy(device=env.device)
 ids=torch.arange(n,device=env.device);indices=torch.tensor([i for cap,i in entries],device=env.device)
 env._reset_idx(ids);env._landing_task.reset(ids,state_indices=indices);env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.physics_dt)
 env.test_caps=torch.tensor([math.radians(cap) if cap else 10. for cap,i in entries],device=env.device)
 env.test_loads=torch.tensor([s['normal_forces_n'] for s in env._landing_task.bank['states']],device=env.device)[indices].clone()
 env.test_weight=float(env.robot.root_physx_view.get_masses()[0].sum())*9.81
 env.test_knees=[env._joint_names.index(x) for x in ('left_leg_joint18','right_leg_joint18')]
 obs=wrapped.get_observations();active=np.ones(n,dtype=bool);samples=[[] for _ in entries];peak_torque=0.
 for step in range(240):
  with torch.no_grad():actions=policy(obs)
  obs,reward,done,_=wrapped.step(actions)
  assert torch.isfinite(obs['policy']).all() and torch.isfinite(reward).all();assert not env.robot.permanent_wrench_composer.active
  peak_torque=max(peak_torque,float(env.robot.data.applied_torque[:,env._joint_ids].abs().max()));assert peak_torque<=7.5001
  keys=['height_m','tilt_deg','forward_distance_m','completed_steps','forward_completed_steps','height_fail','knee_fail','tilt_fail','root_forward_velocity_m_s']
  values=torch.stack([env._eval_snapshot[k].float() for k in keys],1).cpu().numpy();ends=done.cpu().numpy().astype(bool)
  for i in range(n):
   if active[i]:samples[i].append(dict(zip(keys,values[i].tolist())))
  active &= ~ends
  if not active.any():break
 for i,(cap,state) in enumerate(entries):
  rows=samples[i];last=rows[-1];report['cases'].append({'cap_deg':cap,'state_index':state,'duration_s':len(rows)/60,'completed_steps':last['completed_steps'],'forward_steps':last['forward_completed_steps'],'last_height_m':last['height_m'],'forward_m':last['forward_distance_m'],'failure_reasons':[k for k in ('height_fail','knee_fail','tilt_fail') if last[k]],'samples':rows})
 report['max_torque_nm']=peak_torque;report['summary']=[]
 for cap in (None,23,20):
  sub=[c for c in report['cases'] if c['cap_deg']==cap];summary={'cap_deg':cap,'mean_duration_s':float(np.mean([c['duration_s'] for c in sub])),'mean_completed_steps':float(np.mean([c['completed_steps'] for c in sub])),'mean_forward_m':float(np.mean([c['forward_m'] for c in sub]))};report['summary'].append(summary);print('GUARD SUMMARY',json.dumps(summary),flush=True)
 (OUT/'report.json').write_text(json.dumps(report,indent=2));env.close()
except Exception:
 traceback.print_exc();raise
finally:app.close()
