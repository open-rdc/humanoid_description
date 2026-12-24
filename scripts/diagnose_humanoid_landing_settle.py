"""Observe the v12 actor beyond its old 50 ms landing termination."""
from pathlib import Path
import sys,json,runpy,traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[1];VERSION=sys.argv[1] if len(sys.argv)>1 else 'v12'
if VERSION not in ('v12','v13'):raise ValueError('Choose v12 or v13')
OUT=ROOT/('logs/diagnostics/landing_settle_comparison' if VERSION=='v13' else 'logs/diagnostics/landing_settle');OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','settle','--num_envs','1','--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/settle_probe_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='settle_probe_environment');app=ns['simulation_app']
import torch
from humanoid_landing_settle_task import initialize_settle_actor
report={'scope':'Noise-free v12 actor with two zero-padded input columns, under the new 200ms stability condition. One continuation per recorded landing state. This diagnoses the old policy, not a newly learned result.','cases':[]}
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=12;cfg.sim.device='cuda:1';cfg.seed=42;cfg.episode_length_s=2;cfg.target_forward_velocity=.2;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01
 env=ns['Humanoid6DofEnv'](cfg=cfg);env.reset();task=env._landing_task;ids=torch.arange(12,device=env.device)
 wrapped=ns['RslRlVecEnvWrapper'](env);runner=ns['OnPolicyRunner'](wrapped,ns['create_runner_cfg'](),log_dir=None,device=env.device)
 checkpoint=ROOT/'logs/rsl_rl/humanoid_6dof_g1_walk_v12_grip_plusx/2026-11-23_02-31-31_664801/model_1499.pt'
 if VERSION=='v13':checkpoint=ROOT/'logs/rsl_rl/humanoid_6dof_g1_walk_v13_settle_plusx/2026-11-23_03-51-39_147354/model_1499.pt'
 report['actor_version']=VERSION
 initialize_settle_actor(runner,checkpoint,ns['USD_PATH']);policy=runner.get_inference_policy(device=env.device)
 env._reset_idx(ids);task.reset(ids,state_indices=ids);env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.physics_dt)
 torch.testing.assert_close(env.robot.data.joint_pos,task.tensors['joint_pos'],atol=1e-6,rtol=1e-5)
 torch.testing.assert_close(env.robot.data.joint_vel,task.tensors['joint_vel'],atol=1e-6,rtol=1e-5)
 obs=wrapped.get_observations();assert obs['policy'].shape==(12,48) and torch.isfinite(obs['policy']).all()
 torch.testing.assert_close(obs['policy'][:,36:38],torch.nn.functional.one_hot(task.goals,2).float())
 assert not obs['policy'][:,46:].any()
 report['material_readback']=task.material_readback
 active=np.ones(12,dtype=bool);samples=[[] for _ in range(12)];max_torque=0.
 for step in range(120):
  with torch.no_grad():actions=policy(obs)
  obs,reward,done,_=wrapped.step(actions)
  assert torch.isfinite(obs['policy']).all() and torch.isfinite(reward).all()
  max_torque=max(max_torque,float(env.robot.data.applied_torque[:,env._joint_ids].abs().max()));assert max_torque<=7.5001
  keys=['height_m','tilt_deg','knee_fail','height_fail','tilt_fail','timeout','landing_success_event','valid_forward_landing_count','landing_pending','landing_stable','landing_hold_s','landing_point_speed_m_s','root_forward_velocity_m_s','root_pitch_rate_rad_s']+[f'foot/{i}/{k}' for i in (0,1) for k in ('contact','slip_m_s','contact_point_valid','exact_sole_height_m')]
  values=torch.stack([env._eval_snapshot[k].float() for k in keys],1).detach().cpu().numpy();ends=done.detach().cpu().numpy().astype(bool)
  for i in range(12):
   if active[i]:samples[i].append(dict(zip(keys,values[i].tolist())))
  active &= ~ends
  if not active.any():break
 for i,rows in enumerate(samples):
  pending=[r for r in rows if r['landing_pending']]
  report['cases'].append({'state_index':i,'goal_side':int(task.bank['states'][i]['goal_swing_side']),'success_200ms':any(r['landing_success_event'] for r in rows),'qualified_touchdowns':sum(r['valid_forward_landing_count'] for r in rows),'best_consecutive_stable_hold_s':max(r['landing_hold_s'] for r in rows),'knee_fail':bool(rows[-1]['knee_fail']),'duration_s':len(rows)/60,'post_landing_peak_tilt_deg':max((r['tilt_deg'] for r in pending),default=None),'post_landing_mean_goal_contact_speed_m_s':float(np.mean([r['landing_point_speed_m_s'] for r in pending])) if pending else None,'samples':rows})
 assert all(c['duration_s']>=5/60 for c in report['cases']),'Immediate reset after restoration'
 report['max_torque_nm']=max_torque;report['successes_200ms']=sum(c['success_200ms'] for c in report['cases']);report['states_with_qualified_touchdown']=sum(c['qualified_touchdowns']>0 for c in report['cases']);report['passed']=True
 (OUT/'report.json').write_text(json.dumps(report,indent=2));print('SETTLE PROBE PASSED',json.dumps({k:v for k,v in report.items() if k not in ('cases','material_readback')}),flush=True)
 env.close()
except Exception:
 traceback.print_exc();raise
finally:app.close()
