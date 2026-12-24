"""Measure bilateral load-response signs, then test bounded load feedback without lifting."""
from pathlib import Path
import sys,runpy,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/diagnostics/double_support_load_pitch';OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','phase','--num_envs','1','--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/double_support_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='double_support_environment');app=ns['simulation_app']
import torch
from humanoid_kinematics import HumanoidKinematics
from humanoid_support_gravity import double_support_torques
from humanoid_support_attitude import supporting_foot_attitude_jacobian
from scipy.spatial.transform import Rotation
kin=HumanoidKinematics(ns['USD_PATH']);names=ns['CONTROLLED_JOINTS'];nom=np.array([ns['NOMINAL_JOINT_POS'][n] for n in names])
ff,residual=double_support_torques(kin,names,nom,np.eye(3))
jac=.5*(supporting_foot_attitude_jacobian(kin,names,nom,0,np.eye(3))+supporting_foot_attitude_jacobian(kin,names,nom,1,np.eye(3)))
pitch_jac=jac[1].copy();pitch_jac[[0,1,4,5]]=0
report={'model':ns['USD_PATH'],'nominal_double_support_feedforward_nm':ff.tolist(),'nominal_base_moment_residual_nm':residual.tolist(),
 'scope':'Same grounded initial pose, six original motors, PD 60/0.2, total torque cap 7.5Nm, action amplitude .25rad; no lift targets, no external/root forces, no learning. Hip-roll load control capped at 6deg; hip-pitch attitude correction capped at 3deg; original action range is unchanged.', 'cases':[],'response':{}}
def save():(OUT/'report.json').write_text(json.dumps(report,indent=2))
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=1;cfg.sim.device='cuda:1';cfg.seed=42;cfg.target_forward_velocity=.2;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01
 env=ns['Humanoid6DofEnv'](cfg=cfg)
 patterns={'same':np.array([1.,1.,0,0,0,0]),'opposite':np.array([1.,-1.,0,0,0,0])}
 def trial(label,kind,pattern=None,amplitude=0.,side=0,kp=.4,ki=.6,slope=1.,seconds=2.,target_share=.6,pitch_kp=0.,pitch_kd=0.,max_correction_deg=3.):
    env._nominal_effort.zero_();env.reset();env._gait_phase[:]=0
    env._nominal_effort[:]=torch.tensor(np.clip(ff,-7.5,7.5) if kind!='zero_baseline' else np.zeros(6),device=env.device,dtype=torch.float32)
    rows=[];measured=.5;integral=0.;run=best=0;pitch=omega=0.;pitch_correction=np.zeros(6)
    for step in range(round(seconds/env.step_dt)):
     t=(step+1)*env.step_dt;blend=min(1.,t/.5);blend=blend*blend*(3-2*blend);target=.5+((target_share-.5) if side==0 else - (target_share-.5))*blend
     if kind=='feedback':
      error=target-measured;candidate=integral+ki*error*env.step_dt
      u=np.clip((kp*error+candidate)/slope,-np.deg2rad(max_correction_deg),np.deg2rad(max_correction_deg))
      if abs((kp*error+candidate)/slope)<np.deg2rad(max_correction_deg) or error*u*slope<0:integral=candidate
     else:u=amplitude*blend if pattern is not None else 0.
     requested=-pitch_jac*(pitch_kp*pitch+pitch_kd*omega)/(pitch_jac@pitch_jac+.05**2)
     pitch_correction+=.25*(np.clip(requested,-np.deg2rad(3),np.deg2rad(3))-pitch_correction)
     desired=nom+(pattern*u if pattern is not None else np.zeros(6))+pitch_correction
     desired=np.clip(desired,nom-.25,nom+.25)
     action=torch.tensor(((desired-nom)/.25)[None,:],device=env.device,dtype=torch.float32)
     _,_,terminated,truncated,_=env.step(action)
     quat=env.robot.data.root_quat_w[0].detach().cpu().numpy()
     pitch=Rotation.from_quat(np.roll(quat,-1)).as_rotvec()[1]
     omega=float(env.robot.data.root_ang_vel_b[0,1].item())
     keys=list(env._eval_snapshot);values=torch.stack([env._eval_snapshot[k][0].float() for k in keys]).detach().cpu().tolist();row=dict(zip(keys,values))
     loads=np.array([row[f'foot/{i}/normal_force_z_n'] for i in (0,1)]);total=loads.sum();share=float(loads[0]/max(1.,total))
     if total>10:measured+=.2*(share-measured)
     both=bool(row['foot/0/contact'] and row['foot/1/contact']);safe=both and row['tilt_deg']<15 and row['height_m']>.26 and total>kin.mass*9.81*.7 and not (terminated[0] or truncated[0])
     success=safe and t>=.5 and abs(share-target)<=.015 and ((share>=.515) if side==0 else (share<=.485))
     run=run+1 if success else 0;best=max(best,run)
     row.update(time_s=t,left_load_share=share,filtered_left_load_share=measured,target_left_load_share=target,hip_correction_rad=float(u),both_contact_safe=bool(safe),load_shift_success=bool(success));rows.append(row)
     if max(abs(v) for k,v in row.items() if k.startswith('joint/') and k.endswith('/torque_nm'))>7.5001:raise RuntimeError('Torque cap exceeded')
     if terminated[0] or truncated[0]:break
    safe_rows=[r for r in rows if r['both_contact_safe'] and r['time_s']>=.3]
    summary={'label':label,'kind':kind,'support_side':side,'target_share':target_share,'pitch_kp':pitch_kp,'pitch_kd':pitch_kd,'max_correction_deg':max_correction_deg,'duration_s':len(rows)*env.step_dt,'best_target_load_hold_s':best*env.step_dt,
      'mean_safe_left_share':float(np.mean([r['left_load_share'] for r in safe_rows])) if safe_rows else None,
      'max_safe_left_share':max((r['left_load_share'] for r in safe_rows),default=None),'min_safe_left_share':min((r['left_load_share'] for r in safe_rows),default=None),
      'safe_double_contact_fraction':sum(r['both_contact_safe'] for r in rows)/len(rows),'max_tilt_deg':max(r['tilt_deg'] for r in rows),
      'termination':{k:bool(rows[-1][k]) for k in ('height_fail','tilt_fail','knee_fail','timeout')}}
    (OUT/(label+'.json')).write_text(json.dumps(rows,indent=2));report['cases'].append(summary);save();print('RESULT',json.dumps(summary),flush=True)
    return summary
 for kp,kd in ((.2,.04),(.4,.08)):
    trial(f'pitch_baseline_{kp}','gravity_baseline',seconds=3.,pitch_kp=kp,pitch_kd=kd)
 previous=json.loads((ROOT/'logs/diagnostics/double_support_load/report.json').read_text())
 name=previous['selected_pattern'];slope=previous['selected_slope_per_rad']
 report['selected_pattern']=name;report['selected_slope_per_rad']=slope;save()
 for target in (.52,.55):
    for side in (0,1):
     trial(f'pitch_feedback_{target}_side_{side}','feedback',pattern=patterns[name],side=side,kp=.2,ki=.3,slope=slope,seconds=3.,target_share=target,pitch_kp=.4,pitch_kd=.08,max_correction_deg=6.)
 env.close()
except Exception:
 import traceback
 traceback.print_exc();raise
finally:
 save();app.close()
