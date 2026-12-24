"""Measure bilateral load-response signs, then test bounded load feedback without lifting."""
from pathlib import Path
import sys,runpy,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/diagnostics/double_support_load';OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','phase','--num_envs','1','--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/double_support_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='double_support_environment');app=ns['simulation_app']
import torch
from humanoid_kinematics import HumanoidKinematics
from humanoid_support_gravity import double_support_torques
kin=HumanoidKinematics(ns['USD_PATH']);names=ns['CONTROLLED_JOINTS'];nom=np.array([ns['NOMINAL_JOINT_POS'][n] for n in names])
ff,residual=double_support_torques(kin,names,nom,np.eye(3))
report={'model':ns['USD_PATH'],'nominal_double_support_feedforward_nm':ff.tolist(),'nominal_base_moment_residual_nm':residual.tolist(),
 'scope':'Same grounded initial pose, six original motors, PD 60/0.2, total torque cap 7.5Nm, action amplitude .25rad; no lift targets, no external/root forces, no learning. Controller moves only hip-roll targets, capped at 3deg.', 'cases':[],'response':{}}
def save():(OUT/'report.json').write_text(json.dumps(report,indent=2))
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=1;cfg.sim.device='cuda:1';cfg.seed=42;cfg.target_forward_velocity=.2;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01
 env=ns['Humanoid6DofEnv'](cfg=cfg)
 patterns={'same':np.array([1.,1.,0,0,0,0]),'opposite':np.array([1.,-1.,0,0,0,0])}
 def trial(label,kind,pattern=None,amplitude=0.,side=0,kp=.4,ki=.6,slope=1.,seconds=2.):
    env._nominal_effort.zero_();env.reset();env._gait_phase[:]=0
    env._nominal_effort[:]=torch.tensor(np.clip(ff,-7.5,7.5) if kind!='zero_baseline' else np.zeros(6),device=env.device,dtype=torch.float32)
    rows=[];measured=.5;integral=0.;run=best=0
    for step in range(round(seconds/env.step_dt)):
     t=(step+1)*env.step_dt;blend=min(1.,t/.5);blend=blend*blend*(3-2*blend);target=.5+(.1 if side==0 else -.1)*blend
     if kind=='feedback':
      error=target-measured;candidate=integral+ki*error*env.step_dt
      u=np.clip((kp*error+candidate)/slope,-np.deg2rad(3),np.deg2rad(3))
      if abs((kp*error+candidate)/slope)<np.deg2rad(3) or error*u*slope<0:integral=candidate
     else:u=amplitude*blend if pattern is not None else 0.
     desired=nom+(pattern*u if pattern is not None else np.zeros(6))
     action=torch.tensor(((desired-nom)/.25)[None,:],device=env.device,dtype=torch.float32)
     _,_,terminated,truncated,_=env.step(action)
     keys=list(env._eval_snapshot);values=torch.stack([env._eval_snapshot[k][0].float() for k in keys]).detach().cpu().tolist();row=dict(zip(keys,values))
     loads=np.array([row[f'foot/{i}/normal_force_z_n'] for i in (0,1)]);total=loads.sum();share=float(loads[0]/max(1.,total))
     if total>10:measured+=.2*(share-measured)
     both=bool(row['foot/0/contact'] and row['foot/1/contact']);safe=both and row['tilt_deg']<15 and row['height_m']>.26 and total>kin.mass*9.81*.7 and not (terminated[0] or truncated[0])
     success=safe and t>=.5 and abs(share-target)<=.05
     run=run+1 if success else 0;best=max(best,run)
     row.update(time_s=t,left_load_share=share,filtered_left_load_share=measured,target_left_load_share=target,hip_correction_rad=float(u),both_contact_safe=bool(safe),load_shift_success=bool(success));rows.append(row)
     if max(abs(v) for k,v in row.items() if k.startswith('joint/') and k.endswith('/torque_nm'))>7.5001:raise RuntimeError('Torque cap exceeded')
     if terminated[0] or truncated[0]:break
    safe_rows=[r for r in rows if r['both_contact_safe'] and r['time_s']>=.3]
    summary={'label':label,'kind':kind,'support_side':side,'duration_s':len(rows)*env.step_dt,'best_target_load_hold_s':best*env.step_dt,
      'mean_safe_left_share':float(np.mean([r['left_load_share'] for r in safe_rows])) if safe_rows else None,
      'max_safe_left_share':max((r['left_load_share'] for r in safe_rows),default=None),'min_safe_left_share':min((r['left_load_share'] for r in safe_rows),default=None),
      'safe_double_contact_fraction':sum(r['both_contact_safe'] for r in rows)/len(rows),'max_tilt_deg':max(r['tilt_deg'] for r in rows),
      'termination':{k:bool(rows[-1][k]) for k in ('height_fail','tilt_fail','knee_fail','timeout')}}
    (OUT/(label+'.json')).write_text(json.dumps(rows,indent=2));report['cases'].append(summary);save();print('RESULT',json.dumps(summary),flush=True)
    return summary
 trial('zero_baseline','zero_baseline',seconds=2)
 trial('double_gravity_baseline','gravity_baseline',seconds=2)
 options=[]
 for name,pattern in patterns.items():
    responses=[]
    for sign in (-1,1):responses.append(trial(f'probe_{name}_{sign}','probe',pattern=pattern,amplitude=sign*.04,seconds=1.))
    if all(v['mean_safe_left_share'] is not None for v in responses):
     slope=(responses[1]['mean_safe_left_share']-responses[0]['mean_safe_left_share'])/.08
     report['response'][name]={'slope_per_rad':slope,'negative_probe':responses[0],'positive_probe':responses[1]};save()
     if abs(slope)>.1:options.append((abs(slope),name,slope))
 if options:
    _,name,slope=max(options);report['selected_pattern']=name;report['selected_slope_per_rad']=slope;save()
    for side in (0,1):
     for gain in (.4,.8):trial(f'feedback_side_{side}_gain_{gain}','feedback',pattern=patterns[name],side=side,kp=gain,ki=gain*1.5,slope=slope,seconds=3.)
 env.close()
except Exception:
 import traceback
 traceback.print_exc();raise
finally:
 save();app.close()
