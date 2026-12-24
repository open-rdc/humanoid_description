"""Validate v21 control/observations, reset isolation and independent gravity math."""
from pathlib import Path
import sys,json,runpy,traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/diagnostics/loadshift_validation';OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','loadshift','--num_envs','1','--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/loadshift_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='loadshift_validation_environment');app=ns['simulation_app']
import torch
from scipy.spatial.transform import Rotation
from humanoid_kinematics import HumanoidKinematics
from humanoid_support_gravity import double_support_torques
from humanoid_loadshift_task import configure_loadshift_policy
report={'scope':'Untrained fresh v21 actor. Original grounded bank only. Zero-mean baseline and std=0.35 exploration are smoke tests, not learned walking or successful transfer.','cases':[]}
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=32;cfg.sim.device='cuda:1';cfg.seed=42;cfg.episode_length_s=4.;cfg.target_forward_velocity=0.;cfg.action_scale=(.6,.6,.25,.25,.25,.25);cfg.march_clearance_m=.01
 env=ns['Humanoid6DofEnv'](cfg=cfg);env.reset();task=env._landing_task;ids=torch.arange(32,device=env.device);indices=ids%16
 wrapped=ns['RslRlVecEnvWrapper'](env);runner=ns['OnPolicyRunner'](wrapped,ns['create_runner_cfg'](),log_dir=None,device=env.device);configure_loadshift_policy(runner,fresh=True)
 policy=runner.get_inference_policy(device=env.device)
 def restore():
  env._reset_idx(ids);task.reset(ids,state_indices=indices);env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.physics_dt)
 restore();expected=task.tensors['root_state'][indices].clone();expected[:,:3]+=env.scene.env_origins
 torch.testing.assert_close(env.robot.data.root_state_w,expected,atol=1e-5,rtol=1e-5)
 torch.testing.assert_close(env.robot.data.joint_pos,task.tensors['joint_pos'][indices],atol=1e-5,rtol=1e-5)
 assert wrapped.get_observations()['policy'].shape==(32,58)
 assert not task.controller.ff.any() and not task.support_hold.any()
 for _ in range(8):
  _,reward,done,_=wrapped.step(torch.zeros(32,6,device=env.device));assert torch.isfinite(reward).all() and not done.any() and not task.success.any()
 # Compare vectorized actual-body moment calculation with independent USD FK.
 before=task.controller.ff.clone();task.controller.update(task.goal,torch.full((32,),.5,device=env.device))
 instantaneous=(task.controller.ff-.8*before)/.2
 kin=HumanoidKinematics(ns['USD_PATH']);i=0;d=env.robot.data;root_index=env.robot.body_names.index('waist_link')
 q=d.joint_pos[i,env._joint_ids].cpu().numpy();quat=d.body_link_quat_w[i,root_index].cpu().numpy();R=Rotation.from_quat(np.roll(quat,-1)).as_matrix();origin=d.body_link_pos_w[i,root_index].cpu().numpy()
 loads=np.array([max(0,float(s.data.force_matrix_w[i,0,0,2])) for s in env._foot_sensors]);loads*=env._foot_contact[i].cpu().numpy();shares=loads/loads.sum()
 points=np.stack([s.data.contact_pos_w[i,0,0].cpu().numpy() for s in env._foot_sensors])-origin
 expected_tau,_=double_support_torques(kin,ns['CONTROLLED_JOINTS'],q,R,shares,contact_points=points)
 error=float(np.max(np.abs(instantaneous[i].cpu().numpy()-np.clip(expected_tau,-7.5,7.5))))
 print('GRAVITY COMPARISON',error,instantaneous[i].cpu().tolist(),expected_tau.tolist(),flush=True);assert error<.15
 restore();obs=wrapped.get_observations();active=np.ones(32,dtype=bool);rows=[[] for _ in range(32)];peak=0.;max_step=0.
 keys=['height_m','tilt_deg','height_fail','tilt_fail','knee_fail','loadshift_goal','loadshift_target_share','loadshift_support_share','loadshift_hold_s','loadshift_qualified','loadshift_success_event','loadshift_ff_abs_nm']
 keys += [f'joint/{name}/{f}' for name in ns['CONTROLLED_JOINTS'] for f in ('position_rad','target_rad','torque_nm')]
 for step in range(240):
  prev=env._joint_targets.clone()
  with torch.no_grad():mean=policy(obs)
  assert mean.abs().max()<=1
  action=mean.clone();action[16:]+=.35*torch.randn_like(action[16:])
  obs,reward,done,_=wrapped.step(action)
  assert torch.isfinite(obs['policy']).all() and torch.isfinite(reward).all() and not env.robot.permanent_wrench_composer.active
  live=torch.tensor(active,device=env.device)&~done.bool()
  if live.any():max_step=max(max_step,float((env._joint_targets[live]-prev[live]).abs().max()))
  assert max_step<=2.5/60+1e-5
  snapshot=env._eval_snapshot;success=snapshot['loadshift_success_event']&torch.tensor(active,device=env.device)
  if success.any():
   assert (snapshot['loadshift_hold_s'][success]>=.2-1e-6).all() and snapshot['loadshift_qualified'][success].all() and done[success].all()
  values=torch.stack([snapshot[k].float() for k in keys],1).cpu().numpy()
  for i in range(32):
   if active[i]:rows[i].append(dict(zip(keys,values[i].tolist())))
  active &= ~done.cpu().numpy().astype(bool)
  if not active.any():break
 for i,samples in enumerate(rows):
  peak=max(peak,max(abs(x[f'joint/{n}/torque_nm']) for x in samples for n in ns['CONTROLLED_JOINTS']));assert peak<=7.5001
  report['cases'].append({'mode':'zero_mean' if i<16 else 'exploration','state_index':i%16,'duration_s':len(samples)/60,'success':bool(samples[-1]['loadshift_success_event']),'samples':samples})
 # Force controller buffers dirty, then prove complete reset isolation.
 task.controller.ff[:]=3;task.controller.left_share[:]=.8;task.support_hold[:]=.1;task.controller.feedback[:]=.04
 restore();assert not task.controller.ff.any() and not task.support_hold.any() and not task.controller.feedback.any()
 torch.testing.assert_close(task.controller.left_share,torch.full_like(task.controller.left_share,.5));assert not env._nominal_effort.any()
 report.update(passed=True,observation_shape=[32,58],independent_gravity_max_error_nm=error,max_torque_nm=peak,max_target_step_rad=max_step,external_support=False,reset_isolation=True)
 (OUT/'report.json').write_text(json.dumps(report,indent=2));print('LOADSHIFT VALIDATION PASSED',json.dumps({k:v for k,v in report.items() if k!='cases'}),flush=True);env.close()
except Exception:traceback.print_exc();raise
finally:app.close()
