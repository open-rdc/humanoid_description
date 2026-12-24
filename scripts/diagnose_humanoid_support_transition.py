"""Free-base transition from nominal standing; no root teleport, external force or learning."""
from pathlib import Path
import sys,runpy,json
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/diagnostics/support_transition';OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','phase','--num_envs','1','--headless','--device','cuda:1',
 '--play','--play_steps','1','--eval_report','/tmp/support_transition_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='support_transition_environment');app=ns['simulation_app']
import torch
from humanoid_kinematics import HumanoidKinematics
from humanoid_support_gravity import compensation_torques
kin=HumanoidKinematics(ns['USD_PATH']);names=ns['CONTROLLED_JOINTS'];nom=np.array([ns['NOMINAL_JOINT_POS'][n] for n in names])
poses=json.loads((ROOT/'logs/diagnostics/support_margin_centered_physics/candidate_support_poses.json').read_text())
report={'model':ns['USD_PATH'],'physics_dt':1/480,'control_dt':1/60,'kp':60,'kd':.2,'torque_limit_nm':7.5,
 'scope':'All cases start from the unchanged nominal grounded pose. Only joint targets and gravity feedforward change. No root teleport, external force, attitude feedback or learning. Fixed target-pose gravity compensation is a diagnostic approximation during transition.', 'cases':[]}
def save():(OUT/'report.json').write_text(json.dumps(report,indent=2))
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=1;cfg.sim.device='cuda:1';cfg.seed=42;cfg.target_forward_velocity=.2;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01
 env=ns['Humanoid6DofEnv'](cfg=cfg)
 for side in (0,1):
  pose=poses[str(side)];q=np.asarray(pose['q_rad']);rotation=Rotation.from_quat(np.roll(pose['root_quat_wxyz'],-1)).as_matrix();ff=compensation_torques(kin,names,q,side,rotation)
  if np.any(abs(q-nom)>.250001):raise RuntimeError('Candidate exceeds unchanged action range')
  for duration in (.4,.8,1.2):
   for mode in ('no_compensation','ramp','load_gated'):
    env._nominal_effort.zero_();env.reset();env._gait_phase[:]=0
    rows=[];run=best=post_run=post_best=0;support_share=.5;filtered_gate=0.
    for step in range(int((duration+2)/env.step_dt)):
     t=(step+1)*env.step_dt;fraction=min(1,t/duration);blend=fraction*fraction*(3-2*fraction)
     desired=nom+(q-nom)*blend
     gate=0. if mode=='no_compensation' else blend
     if mode=='load_gated':
      filtered_gate+=.25*(np.clip((support_share-.5)/.35,0,1)-filtered_gate)
      gate*=filtered_gate
     env._nominal_effort[:]=torch.tensor(np.clip(ff*gate,-7.5,7.5),device=env.device,dtype=torch.float32)
     action=torch.tensor(((desired-nom)/.25)[None,:],device=env.device,dtype=torch.float32)
     _,_,terminated,truncated,_=env.step(action)
     keys=list(env._eval_snapshot);values=torch.stack([env._eval_snapshot[k][0].float() for k in keys]).detach().cpu().tolist();row=dict(zip(keys,values))
     forces=[row[f'foot/{i}/normal_force_z_n'] for i in (0,1)];support_share=forces[side]/max(1,sum(forces))
     good=(row[f'foot/{side}/contact'] and not row[f'foot/{1-side}/contact'] and row[f'foot/{1-side}/exact_sole_height_m']>=.008
           and forces[side]>=kin.mass*9.81*.7 and row['tilt_deg']<20 and not (terminated[0] or truncated[0]))
     run=run+1 if good else 0;best=max(best,run)
     post_run=post_run+1 if good and fraction>=1 else 0;post_best=max(post_best,post_run)
     row.update(time_s=t,target_fraction=blend,compensation_gain=float(gate),support_load_share=float(support_share),single_support_success=bool(good));rows.append(row)
     peak=max(abs(v) for k,v in row.items() if k.startswith('joint/') and k.endswith('/torque_nm'))
     if peak>7.5001:raise RuntimeError('Actuator torque cap exceeded')
     if terminated[0] or truncated[0]:break
    entry={'support_side':side,'shift_duration_s':duration,'mode':mode,'duration_s':len(rows)*env.step_dt,
      'reached_final_command':bool(rows[-1]['target_fraction']>=1),'best_single_support_s':best*env.step_dt,'best_after_transition_single_support_s':post_best*env.step_dt,
      'max_swing_sole_height_m':max(v[f'foot/{1-side}/exact_sole_height_m'] for v in rows),
      'max_support_slip_m_s':max(v[f'foot/{side}/slip_m_s'] for v in rows if v[f'foot/{side}/contact']) if any(v[f'foot/{side}/contact'] for v in rows) else None,
      'max_applied_torque_nm':max(abs(v) for row in rows for k,v in row.items() if k.startswith('joint/') and k.endswith('/torque_nm')),
      'termination':{k:bool(rows[-1][k]) for k in ('height_fail','tilt_fail','knee_fail','timeout')}}
    label=f'support_{side}_shift_{duration}_{mode}';(OUT/(label+'.json')).write_text(json.dumps(rows,indent=2));report['cases'].append(entry);save();print('RESULT',json.dumps(entry),flush=True)
 env.close()
except Exception:
 import traceback
 traceback.print_exc();raise
finally:
 save();app.close()
