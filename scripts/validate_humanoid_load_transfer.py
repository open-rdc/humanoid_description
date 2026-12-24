"""Verify that physics switches goals only after real receiving-load dwell."""
from pathlib import Path
import sys,json,runpy,traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[1];MODE=sys.argv[1] if len(sys.argv)>1 else 'policy'
if MODE not in ('policy','reference'):raise ValueError('Choose policy or reference')
PROFILE=sys.argv[2] if len(sys.argv)>2 else 'transfer'
if PROFILE not in ('transfer','steady'):raise ValueError('Choose transfer or steady')
OUT=ROOT/('logs/diagnostics/steady_support_validation' if PROFILE=='steady' else 'logs/diagnostics/load_transfer_validation');OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile',PROFILE,'--num_envs','1','--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/transfer_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='transfer_validation_environment');app=ns['simulation_app']
import torch
from humanoid_load_transfer_task import initialize_transfer_actor
from humanoid_step_reference import reference_action,mirror_actions
reference=np.array(json.loads((ROOT/'logs/diagnostics/coordinated_step/reference_actions.json').read_text())['actions'])
report={'scope':'Noiseless source actor under load-confirmed transitions; no new training result claimed.','profile':PROFILE,'cases':[]}
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=16;cfg.sim.device='cuda:1';cfg.seed=42;cfg.episode_length_s=4;cfg.target_forward_velocity=.05;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01
 env=ns['Humanoid6DofEnv'](cfg=cfg);env.reset();task=env._landing_task;ids=torch.arange(16,device=env.device)
 wrapped=ns['RslRlVecEnvWrapper'](env);runner=ns['OnPolicyRunner'](wrapped,ns['create_runner_cfg'](),log_dir=None,device=env.device)
 source=ROOT/'logs/rsl_rl/humanoid_6dof_g1_walk_v16_catch_plusx/2026-11-23_15-13-25_579948/model_1499.pt'
 if PROFILE=='steady':
  source=ROOT/'logs/rsl_rl/humanoid_6dof_g1_walk_v17_transfer_plusx/2026-11-24_03-07-02_353800/model_1499.pt'
  from humanoid_steady_support_task import initialize_steady_actor
  initialize_steady_actor(runner,source,ns['USD_PATH'])
 else:initialize_transfer_actor(runner,source,ns['USD_PATH'])
 policy=runner.get_inference_policy(device=env.device)
 def restore():
  env._reset_idx(ids);task.reset(ids,state_indices=ids);env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.physics_dt)
 restore();expected=task.tensors['root_state'].clone();expected[:,:3]+=env.scene.env_origins
 torch.testing.assert_close(env.robot.data.root_state_w,expected,atol=1e-5,rtol=1e-5)
 torch.testing.assert_close(env.robot.data.joint_pos,task.tensors['joint_pos'],atol=1e-6,rtol=1e-5)
 assert wrapped.get_observations()['policy'].shape==(16,54)
 for _ in range(5):
  _,reward,done,_=wrapped.step(torch.zeros(16,6,device=env.device));assert torch.isfinite(reward).all() and not done.any() and not task.completed_steps.any()
 restore();initial_goals=task.goal.clone();obs=wrapped.get_observations();active=torch.ones(16,device=env.device,dtype=torch.bool);confirmed=torch.zeros(16,device=env.device,dtype=torch.long);wait_frames=0;max_torque=0.;samples=[[] for _ in range(16)]
 for step in range(240):
  old_goal=task.goal.clone();old_length=env.episode_length_buf.clone();old_count=task.completed_steps.clone()
  with torch.no_grad():action=policy(obs)
  if MODE=='reference':
   a=np.array([reference_action(reference if side==0 else mirror_actions(reference),step) for side in initial_goals.cpu().tolist()])
   action=torch.tensor(a,device=env.device,dtype=torch.float32)
  obs,reward,done,_=wrapped.step(action)
  assert torch.isfinite(obs['policy']).all() and torch.isfinite(reward).all();assert not env.robot.permanent_wrench_composer.active
  max_torque=max(max_torque,float(env.robot.data.applied_torque[:,env._joint_ids].abs().max()));assert max_torque<=7.5001
  snap=env._eval_snapshot
  if PROFILE=='steady':
   milestone=snap['two_step_retained_event']
   assert (snap['forward_completed_steps'][milestone]>=2).all()
   assert (snap['height_m'][milestone]>=.28).all() and (snap['tilt_deg'][milestone]<20).all()
   assert torch.isfinite(snap['lateral_offset_m']).all()
  event=snap['transfer_confirmed_event']&active
  waiting=snap['transfer_pending']&~snap['transfer_load_ready']&active
  wait_frames+=int(waiting.sum())
  if event.any():
   assert (snap['transfer_hold_s'][event]>=.05-1e-6).all() and snap['transfer_load_ready'][event].all()
   assert not done[event].any();torch.testing.assert_close(task.goal[event],1-old_goal[event]);torch.testing.assert_close(task.completed_steps[event],old_count[event]+1)
   torch.testing.assert_close(env.episode_length_buf[event],old_length[event]+1);torch.testing.assert_close(env._gait_phase[event],.5*task.goal[event].float())
  unchanged=active&~event&~done.bool()
  torch.testing.assert_close(task.goal[unchanged],old_goal[unchanged]);confirmed+=event.long()
  keys=['episode_step','transfer_pending','transfer_load_ready','transfer_hold_s','transfer_confirmed_event','transfer_receiving_side','completed_steps','height_m','tilt_deg','knee_fail']+[f'foot/{i}/{k}' for i in (0,1) for k in ('contact','normal_force_z_n','slip_m_s')]
  values=torch.stack([snap[k].float() for k in keys],1).cpu().numpy();live=active.cpu().numpy()
  for i in range(16):
   if live[i]:samples[i].append(dict(zip(keys,values[i].tolist())))
  active &= ~done.bool()
  if MODE=='reference':active &= ~event
  if not active.any():break
 for i in range(16):report['cases'].append({'state_index':i,'confirmed_transfers':int(confirmed[i]),'samples':samples[i]})
 report.update(mode=MODE,passed=True,observation_shape=[16,54],confirmed_transfers=int(confirmed.sum()),waiting_without_premature_goal_flip_frames=wait_frames,max_torque_nm=max_torque,support_during_rollout=False)
 assert wait_frames>0,'No waiting-state gating was exercised'
 (OUT/('reference.json' if MODE=='reference' else 'report.json')).write_text(json.dumps(report,indent=2));print('LOAD TRANSFER VALIDATION PASSED',json.dumps({k:v for k,v in report.items() if k!='cases'}),flush=True);env.close()
except Exception:
 traceback.print_exc();raise
finally:app.close()
