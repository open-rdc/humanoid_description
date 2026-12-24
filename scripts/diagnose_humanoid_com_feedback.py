"""Contact-point/COM position and velocity feedback; diagnostic only, free base."""
from pathlib import Path
import sys,runpy,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/diagnostics/com_contact_feedback';OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','phase','--num_envs','1','--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/com_feedback_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='com_feedback_environment');app=ns['simulation_app']
import torch
from humanoid_kinematics import HumanoidKinematics
from humanoid_support_gravity import double_support_torques
from humanoid_support_com import support_com_jacobian,com_target_correction
kin=HumanoidKinematics(ns['USD_PATH']);names=ns['CONTROLLED_JOINTS'];nom=np.array([ns['NOMINAL_JOINT_POS'][n] for n in names]);ff,residual=double_support_torques(kin,names,nom,np.eye(3))
jac=.5*(support_com_jacobian(kin,names,nom,0,np.eye(3))+support_com_jacobian(kin,names,nom,1,np.eye(3)))
_,nom_com,nom_feet=kin.evaluate(dict(zip(names,nom)))
report={'adopted':False,'model':ns['USD_PATH'],'com_jacobian_m_per_rad':jac.tolist(),'feedforward_nm':ff.tolist(),'cases':[],
 'scope':'No model/gain/motor/action-range changes. COM from link mass properties and velocities; measured foot representative contact positions, not full pressure CoP. Target is between measured contacts. 6deg target correction cap, same ±.25rad action range and 7.5Nm total actuator limit. Both mapping signs are screened because the fixed-foot kinematic approximation is not a full contact-dynamics model.'}
def save():(OUT/'report.json').write_text(json.dumps(report,indent=2))
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=1;cfg.sim.device='cuda:1';cfg.seed=42;cfg.target_forward_velocity=.2;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01
 env=ns['Humanoid6DofEnv'](cfg=cfg);masses=env.robot.root_physx_view.get_masses()[0].to(env.device);mass_weights=masses/masses.sum()
 def trial(label,kp,kd,sign=1,target_share=.5,side=0,seconds=3.):
    env._nominal_effort.zero_();env.reset();env._gait_phase[:]=0
    env._nominal_effort[:]=torch.tensor(np.clip(ff,-7.5,7.5),device=env.device,dtype=torch.float32)
    correction=np.zeros(6);error=np.zeros(2);velocity=np.zeros(2);valid=False;last_contacts=np.array([p[:,:2].mean(axis=0) for p in nom_feet]);rows=[];run=best=load_run=load_best=0
    for step in range(round(seconds/env.step_dt)):
     t=(step+1)*env.step_dt
     requested=sign*com_target_correction(jac,error,velocity,kp,kd) if valid else np.zeros(6)
     correction+=.25*(requested-correction);desired=np.clip(nom+correction,nom-.25,nom+.25)
     action=torch.tensor(((desired-nom)/.25)[None,:],device=env.device,dtype=torch.float32)
     _,_,terminated,truncated,_=env.step(action)
     keys=list(env._eval_snapshot);values=torch.stack([env._eval_snapshot[k][0].float() for k in keys]).detach().cpu().tolist();row=dict(zip(keys,values))
     com=(env.robot.data.body_com_pos_w[0]*mass_weights[:,None]).sum(dim=0).detach().cpu().numpy()
     vel=(env.robot.data.body_com_lin_vel_w[0]*mass_weights[:,None]).sum(dim=0).detach().cpu().numpy()
     contacts=torch.stack([sensor.data.contact_pos_w[0,0,0,:] for sensor in env._foot_sensors]).detach().cpu().numpy()
     forces=np.array([row[f'foot/{i}/normal_force_z_n'] for i in (0,1)]);contact_mask=np.array([bool(row[f'foot/{i}/contact']) for i in (0,1)])
     for i in (0,1):
      if contact_mask[i] and np.isfinite(contacts[i]).all():last_contacts[i]=contacts[i,:2]
     valid=bool(contact_mask.all() and np.isfinite(contacts).all() and forces.sum()>10)
     blend=min(1,t/.8);blend=blend*blend*(3-2*blend)
     left_target=.5+(target_share-.5)*blend*(1 if side==0 else -1)
     target=last_contacts[0]*left_target+last_contacts[1]*(1-left_target)
     raw_error=com[:2]-target;error+=.2*(raw_error-error);velocity+=.2*(np.clip(vel[:2],-.5,.5)-velocity)
     share=forces[0]/max(1,forces.sum());safe=bool(valid and row['tilt_deg']<15 and row['height_m']>.26 and forces.sum()>kin.mass*9.81*.7 and not (terminated[0] or truncated[0]))
     run=run+1 if safe else 0;best=max(best,run)
     load_good=safe and t>=.8 and abs(share-left_target)<.015 and (abs(target_share-.5)<1e-6 or (share>=.515 if side==0 else share<=.485))
     load_run=load_run+1 if load_good else 0;load_best=max(load_best,load_run)
     row.update(time_s=t,com_world_xy=com[:2].tolist(),com_velocity_xy=vel[:2].tolist(),contact_target_xy=target.tolist(),com_error_xy=raw_error.tolist(),contact_points_xy=last_contacts.tolist(),left_load_share=float(share),target_left_load_share=left_target,safe_double_support=safe,load_shift_success=bool(load_good),correction_deg=np.rad2deg(correction).tolist());rows.append(row)
     if max(abs(v) for k,v in row.items() if k.startswith('joint/') and k.endswith('/torque_nm'))>7.5001:raise RuntimeError('Torque cap exceeded')
     if terminated[0] or truncated[0]:break
    safe_rows=[v for v in rows if v['safe_double_support'] and v['time_s']>=.3]
    entry={'label':label,'kp':kp,'kd':kd,'mapping_sign':sign,'target_share':target_share,'side':side,'duration_s':len(rows)*env.step_dt,'best_safe_double_support_s':best*env.step_dt,'best_target_load_hold_s':load_best*env.step_dt,
     'mean_safe_left_load_share':float(np.mean([v['left_load_share'] for v in safe_rows])) if safe_rows else None,
     'rms_safe_com_error_mm':float(np.sqrt(np.mean([np.dot(v['com_error_xy'],v['com_error_xy']) for v in safe_rows]))*1000) if safe_rows else None,
     'termination':{k:bool(rows[-1][k]) for k in ('height_fail','tilt_fail','knee_fail','timeout')}}
    (OUT/(label+'.json')).write_text(json.dumps(rows,indent=2));report['cases'].append(entry);save();print('RESULT',json.dumps(entry),flush=True);return entry
 baseline=trial('gravity_baseline',0,0)
 screen=[]
 for sign in (1,-1):
    for kp,kd in ((.2,.02),(.5,.05),(.8,.08)):
     screen.append(trial(f'neutral_sign_{sign}_gain_{kp}',kp,kd,sign))
 best=max(screen,key=lambda v:(v['best_safe_double_support_s'],v['duration_s']))
 report['screen_best']=best;save()
 for side in (0,1):trial(f'load_52_side_{side}',best['kp'],best['kd'],best['mapping_sign'],target_share=.52,side=side)
 env.close()
except Exception:
 import traceback
 traceback.print_exc();raise
finally:
 save();app.close()
