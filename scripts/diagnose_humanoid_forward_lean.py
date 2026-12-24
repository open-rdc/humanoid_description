"""A/B small forward torso lean with fixed soles, then support-free motion."""
from pathlib import Path
import sys,json,runpy,traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/diagnostics/forward_lean';OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','advance','--num_envs','1','--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/forward_lean_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='forward_lean_environment');app=ns['simulation_app']
import torch
from humanoid_kinematics import HumanoidKinematics
from isaaclab.utils.math import quat_apply
from humanoid_forward_lean import solve_forward_lean
from humanoid_grounded_start import reset_nominal_start,prepare_grounded_start,release_support
kin=HumanoidKinematics(ns['USD_PATH']);names=ns['CONTROLLED_JOINTS']
poses=[solve_forward_lean(kin,names,ns['NOMINAL_JOINT_POS'],ns['START_HEIGHT'],angle) for angle in (0,2,4)]
(OUT/'candidate_poses.json').write_text(json.dumps(poses,indent=2))
entries=[(p,side,repeat) for p in poses for repeat in (0,1) for side in (0,1)];n=len(entries)
report={'scope':'Short diagnostic only. Same v15 actor with per-pose joint target/observation reference bias, or zero actions. Torso lean 0/2/4 degrees; sole poses preserved by IK. Finite torso support is removed before any motion. No model, motor, friction or reward changes. Not a retrained policy.','poses':poses,'cases':[]}
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=n;cfg.sim.device='cuda:1';cfg.seed=42;cfg.episode_length_s=4;cfg.target_forward_velocity=.05;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01
 env=ns['Humanoid6DofEnv'](cfg=cfg);env.reset();task=env._landing_task
 q=torch.tensor([[p['joint_positions'][name] for name in names] for p,side,repeat in entries],device=env.device,dtype=torch.float32)
 env.robot.data.default_joint_pos[:,env._joint_ids]=q;env._default_controlled_joint_pos[:]=q
 for i,(pose,side,repeat) in enumerate(entries):
  env.robot.data.default_root_state[i,:3]=torch.tensor(pose['root_xyz'],device=env.device)
  env.robot.data.default_root_state[i,3:7]=torch.tensor(pose['root_quaternion_wxyz'],device=env.device)
 wrapped=ns['RslRlVecEnvWrapper'](env);runner=ns['OnPolicyRunner'](wrapped,ns['create_runner_cfg'](),log_dir=None,device=env.device)
 checkpoint=ROOT/'logs/rsl_rl/humanoid_6dof_g1_walk_v15_advance_plusx/2026-11-23_06-48-47_797617/model_1499.pt'
 runner.load(str(checkpoint),load_optimizer=False,map_location=env.device);policy=runner.get_inference_policy(device=env.device)
 for mode in ('zero','policy'):
  reset_nominal_start(env,[side for p,side,repeat in entries]);prepare_grounded_start(env,[True]*n);release_support(env.robot)
  task.step_origin[:]=env.robot.data.root_pos_w;task.support_slip.zero_();task.supported_air.zero_();task.forward_steps.zero_();task.completed_steps.zero_();task.step_completed.zero_()
  env._gait_phase[:]=torch.tensor([0. if side==0 else .5 for p,side,repeat in entries],device=env.device)
  com=(env.robot.data.body_com_pos_w*env._body_mass_weights).sum(1);support=env._standing_support_center()
  local_centers=torch.tensor(np.array([p.mean(0) for p in kin.foot_points]),device=env.device,dtype=torch.float32)[None].expand(n,-1,-1)
  feet_center=(env.robot.data.body_link_pos_w[:,env._feet_ids]+quat_apply(env.robot.data.body_link_quat_w[:,env._feet_ids].reshape(-1,4),local_centers.reshape(-1,3)).reshape(n,2,3)).mean(1)
  release={'com_minus_sole_center_x_m':(com[:,0]-feet_center[:,0]).cpu().tolist(),'joint_pos_rad':env.robot.data.joint_pos.cpu().tolist(),'root_quat_wxyz':env.robot.data.root_quat_w.cpu().tolist(),'com_minus_contact_x_m':(com[:,0]-support[:,0]).cpu().tolist(),
    'tilt_deg':torch.rad2deg(torch.acos((-env.robot.data.projected_gravity_b[:,2]).clamp(-1,1))).cpu().tolist(),
    'root_speed_m_s':env.robot.data.root_lin_vel_w.norm(dim=1).cpu().tolist()}
  obs=wrapped.get_observations();active=np.ones(n,dtype=bool);samples=[[] for _ in entries];max_torque=0.
  for step in range(120 if mode=='zero' else 240):
   assert not env.robot.permanent_wrench_composer.active
   with torch.no_grad():action=policy(obs) if mode=='policy' else torch.zeros(n,6,device=env.device)
   obs,reward,done,_=wrapped.step(action)
   assert torch.isfinite(obs['policy']).all() and torch.isfinite(reward).all()
   max_torque=max(max_torque,float(env.robot.data.applied_torque[:,env._joint_ids].abs().max()));assert max_torque<=7.5001
   keys=['forward_distance_m','tilt_deg','height_m','knee_fail','height_fail','tilt_fail','completed_steps','forward_completed_steps','projected_gravity_x','projected_gravity_z' if 'projected_gravity_z' in env._eval_snapshot else 'root_pitch_rate_rad_s']+[f'foot/{i}/{k}' for i in (0,1) for k in ('contact','slip_m_s')]
   values=torch.stack([env._eval_snapshot[k].float() for k in keys],1).cpu().numpy();ends=done.cpu().numpy().astype(bool)
   for i in range(n):
    if active[i]:samples[i].append(dict(zip(keys,values[i].tolist())))
   active &= ~ends
   if not active.any():break
  for i,(pose,side,repeat) in enumerate(entries):
   rows=samples[i];last=rows[-1];slips=[r[f'foot/{s}/slip_m_s'] for r in rows for s in (0,1) if r[f'foot/{s}/contact']]
   report['cases'].append({'mode':mode,'pitch_deg':pose['pitch_deg'],'goal_side':side,'repeat':repeat,'release':{k:v[i] for k,v in release.items()},'duration_s':len(rows)/60,'final_forward_m':last['forward_distance_m'],'peak_forward_m':max(r['forward_distance_m'] for r in rows),'completed_steps':last['completed_steps'],'forward_steps':last['forward_completed_steps'],'mean_contact_slip_m_s':float(np.mean(slips)) if slips else None,'failure_reasons':[k for k in ('height_fail','tilt_fail','knee_fail') if last[k]],'max_torque_nm':max_torque,'samples':rows})
 (OUT/'report.json').write_text(json.dumps(report,indent=2));print('LEAN COMPARISON COMPLETE',flush=True)
 for mode in ('zero','policy'):
  for angle in (0,2,4):
   cases=[c for c in report['cases'] if c['mode']==mode and c['pitch_deg']==angle]
   print(mode,angle,'duration',np.mean([c['duration_s'] for c in cases]),'forward',np.mean([c['final_forward_m'] for c in cases]),'steps',np.mean([c['completed_steps'] for c in cases]),'forward_steps',np.mean([c['forward_steps'] for c in cases]),flush=True)
 env.close()
except Exception:
 traceback.print_exc();raise
finally:app.close()
