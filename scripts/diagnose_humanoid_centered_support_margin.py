"""Compare original support poses with 3/5 degree command-margin poses, with and without attitude feedback."""
from pathlib import Path
import sys,runpy,json,faulthandler
faulthandler.enable()
faulthandler.dump_traceback_later(120,repeat=True)
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/diagnostics/support_margin_centered_physics';OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','phase','--num_envs','1','--headless','--device','cuda:1',
 '--play','--play_steps','1','--eval_report','/tmp/gravity_probe_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='gravity_probe_environment');app=ns['simulation_app']
import torch
from humanoid_kinematics import HumanoidKinematics
from humanoid_support_gravity import compensation_torques,potential_difference_torques
from humanoid_support_attitude import supporting_foot_attitude_jacobian,attitude_target_correction
kin=HumanoidKinematics(ns['USD_PATH']);names=ns['CONTROLLED_JOINTS'];nom=np.array([ns['NOMINAL_JOINT_POS'][n] for n in names])
geometry=json.loads((ROOT/'logs/diagnostics/support_transfer_rock_physics/report.json').read_text())['geometry']
margin_geometry=json.loads((ROOT/'logs/diagnostics/support_margin_centered_search/report.json').read_text())['geometry']
report={'model':ns['USD_PATH'],'physics_dt':1/480,'control_dt':1/60,'kp':60,'kd':.2,'total_actuator_torque_limit_nm':7.5,
 'scope':'Same target pose and initial state in each A/B pair. Constant target-pose gravity feedforward; assumed supporting-foot wrench. No model changes, external forces or learning. Target-relative roll/pitch and angular-rate feedback with 3deg joint correction cap and unchanged action range.',
 'compensation':{},'cases':[]}
def save():(OUT/'report.json').write_text(json.dumps(report,indent=2))
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=1;cfg.sim.device='cuda:1';cfg.seed=42;cfg.target_forward_velocity=.2;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01
 env=ns['Humanoid6DofEnv'](cfg=cfg)
 for side,foot in enumerate(('RP_Calf_Foot','RP_Calf_Foot2')):
  for posture in ('baseline','reserve_3deg','reserve_5deg'):
   pose=geometry[foot+'_current_action_range'] if posture=='baseline' else margin_geometry[foot+'_'+posture];q=np.asarray(pose['q_rad']);quat=np.asarray(pose['root_quat_wxyz']);rotation=Rotation.from_quat(np.roll(quat,-1)).as_matrix()
   ff=compensation_torques(kin,names,q,side,rotation);check=potential_difference_torques(kin,names,q,side,rotation)
   np.testing.assert_allclose(ff,check,atol=1e-5,rtol=1e-5)
   report['compensation'][f'{side}_{posture}']={'joint_names':names,'raw_target_gravity_compensation_nm':ff.tolist(),
    'virtual_work_check_max_error_nm':float(np.max(np.abs(ff-check))),'clipped_feedforward_nm':np.clip(ff,-7.5,7.5).tolist()};save()
   jacobian=supporting_foot_attitude_jacobian(kin,names,q,side,rotation)
   report['compensation'][f'{side}_{posture}']['attitude_jacobian']=jacobian.tolist()
   for repeat in range(1):
    for variant,attitude_kp,attitude_kd in (('gravity_only',0.,0.),('mild',.2,.04)):
     enabled=True
     print('CASE START',side,posture,repeat,variant,flush=True)
     env._nominal_effort.zero_();env.reset();env._gait_phase[:]=0
     print('RESET DONE',flush=True)
     root=env.robot.data.default_root_state.clone();root[:,:3]=torch.tensor(pose['root_xyz'],device=env.device)+env.scene.env_origins
     root[:,3:7]=torch.tensor(quat,device=env.device);root[:,7:]=0
     j=env.robot.data.default_joint_pos.clone();j[:,env._joint_ids]=torch.tensor(q,device=env.device,dtype=j.dtype)
     env.robot.write_root_state_to_sim(root);env.robot.write_joint_state_to_sim(j,torch.zeros_like(j))
     env._joint_targets[:]=j[:,env._joint_ids]
     action=torch.tensor(((q-nom)/.25)[None,:],device=env.device,dtype=torch.float32);env.actions[:]=action
     env.scene.update(env.physics_dt)
     env._nominal_effort[:]=torch.tensor(np.clip(ff,-7.5,7.5) if enabled else np.zeros(6),device=env.device,dtype=torch.float32)
     print('FF READY',flush=True)
     rows=[];run=best=0;filtered_correction=np.zeros(6);previous_error=np.zeros(2);previous_omega=np.zeros(2)
     for step in range(120):
      correction=attitude_target_correction(jacobian,previous_error,previous_omega,attitude_kp,attitude_kd)
      filtered_correction += .25*(correction-filtered_correction)
      desired=q+filtered_correction
      bounded=np.clip(desired,nom-.25,nom+.25)
      action=torch.tensor(((bounded-nom)/.25)[None,:],device=env.device,dtype=torch.float32)
      _,_,terminated,truncated,_=env.step(action)
      actual_quat=env.robot.data.root_quat_w[0].detach().cpu().numpy()
      actual_rotation=Rotation.from_quat(np.roll(actual_quat,-1)).as_matrix()
      previous_error=Rotation.from_matrix(rotation.T@actual_rotation).as_rotvec()[:2]
      omega=env.robot.data.root_ang_vel_w[0].detach().cpu().numpy()
      previous_omega=(rotation.T@omega)[:2]
      snapshot_keys=list(env._eval_snapshot)
      snapshot_values=torch.stack([env._eval_snapshot[k][0].float() for k in snapshot_keys]).detach().cpu().tolist()
      row=dict(zip(snapshot_keys,snapshot_values))
      row['attitude_error_deg']=float(np.rad2deg(np.linalg.norm(previous_error)))
      row['correction_deg']=np.rad2deg(filtered_correction).tolist()
      row['correction_clipped_fraction']=float(np.mean(abs(desired-bounded)>1e-7))
      keys=[k for k in row if k.startswith('joint/') and k.endswith('/position_rad')]
      error=np.array([row[k.replace('position_rad','target_rad')]-row[k] for k in keys])
      good=(row[f'foot/{side}/contact'] and not row[f'foot/{1-side}/contact'] and row[f'foot/{1-side}/exact_sole_height_m']>=.008
            and row[f'foot/{side}/normal_force_z_n']>=kin.mass*9.81*.7 and row['tilt_deg']<20 and not (terminated[0] or truncated[0]))
      run=run+1 if good else 0;best=max(best,run);row.update(time_s=(step+1)*env.step_dt,max_error_deg=float(np.rad2deg(abs(error)).max()),rms_error_deg=float(np.sqrt(np.mean(np.rad2deg(error)**2))),single_support_success=bool(good));rows.append(row)
      if (step+1)%10==0:print('PROGRESS',side,repeat,enabled,step+1,flush=True)
      peak=max(abs(v) for k,v in row.items() if k.startswith('joint/') and k.endswith('/torque_nm'))
      if peak>7.5001:raise RuntimeError('Combined actuator torque exceeded the unchanged limit')
      if terminated[0] or truncated[0]:break
     early=[r for r in rows if r['time_s']<=.2]
     entry={'support_side':side,'repeat':repeat,'gravity_compensation':enabled,'variant':variant,'posture':posture,'minimum_command_margin_deg':float(np.rad2deg(np.minimum(q-(nom-.25),(nom+.25)-q)).min()),'attitude_kp':attitude_kp,'attitude_kd':attitude_kd,'duration_s':len(rows)*env.step_dt,'best_valid_single_support_s':best*env.step_dt,
      'mean_first_200ms_rms_error_deg':float(np.mean([r['rms_error_deg'] for r in early])),
      'mean_correction_clipped_fraction':float(np.mean([v['correction_clipped_fraction'] for v in rows])),
      'max_applied_torque_nm':max(abs(v) for r in rows for k,v in r.items() if k.startswith('joint/') and k.endswith('/torque_nm')),
      'termination':{k:bool(rows[-1][k]) for k in ('height_fail','tilt_fail','knee_fail','timeout')}}
     label=f'support_{side}_{posture}_repeat_{repeat}_{variant}';(OUT/(label+'.json')).write_text(json.dumps(rows,indent=2))
     report['cases'].append(entry);save();print('RESULT',json.dumps(entry),flush=True)
 env.close()
except Exception:
 import traceback
 traceback.print_exc()
 raise
finally:
 save();app.close()
