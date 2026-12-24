"""Short single-step reference tests; no policy training, model edits or external support."""
from pathlib import Path
import sys,runpy,json
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/diagnostics/swing_comparison/manual_with_root';OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','phase','--num_envs','1','--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/short_step_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='short_step_environment');app=ns['simulation_app']
import torch
cls=ns['Humanoid6DofEnv'];original_dones=cls._get_dones
def capture_root(self):
 result=original_dones(self)
 for i,name in enumerate(('w','x','y','z')):self._eval_snapshot['root_quat_'+name]=self.robot.data.root_quat_w[:,i].clone()
 for i,name in enumerate(('x','y','z')):self._eval_snapshot['root_position_'+name]=self.robot.data.root_pos_w[:,i].clone()
 return result
cls._get_dones=capture_root
from humanoid_kinematics import HumanoidKinematics
from humanoid_support_gravity import double_support_torques
kin=HumanoidKinematics(ns['USD_PATH']);names=ns['CONTROLLED_JOINTS'];nom=np.array([ns['NOMINAL_JOINT_POS'][n] for n in names]);ff,_=double_support_torques(kin,names,nom,np.eye(3))
physical=np.array([[kin.stage.GetPrimAtPath('/World/HumanoidRobot/joints/'+n).GetAttribute('physics:'+a+'Limit').Get() for a in ('lower','upper')] for n in names])*np.pi/180
lo=np.maximum(physical[:,0],nom-.25);hi=np.minimum(physical[:,1],nom+.25)

def descriptors(q):
 _,_,feet=kin.evaluate(dict(zip(names,q)))
 return np.array([[p[:,0].mean(),p[:,1].mean(),p[:,2].min()] for p in feet])
reference=descriptors(nom)
report={'model':ns['USD_PATH'],'action_amplitude_rad':.25,'torque_limit_nm':7.5,'step_length_m':.02,'reference':{},'cases':[],
 'scope':'Adaptive gravity approximation: measured normal-load allocation and representative contact points, refreshed at 60Hz and low-pass filtered; not full inverse dynamics. Both feet begin at the unchanged nominal grounded pose. Bounded joint IK references lift one sole and move it 20mm forward. Root never teleported. Same PD/filters/torque limits, no external force, no learning. IK geometry is not a guarantee of physical contact execution.'}
def save():(OUT/'report.json').write_text(json.dumps(report,indent=2))
try:
 paths={}
 for side in (0,):
  for clearance in (.015,):
   key=f'{side}_{clearance}';q=nom.copy();points=[];errors=[]
   for phase in np.linspace(0,1,9):
    target=reference.copy();target[side,0]+=.02*(phase*phase*(3-2*phase));target[side,2]+=clearance*np.sin(np.pi*phase)
    def residual(x):return np.r_[((descriptors(x)-target)/.01).ravel(),.01*(x-nom)]
    fit=least_squares(residual,np.clip(q,lo+1e-8,hi-1e-8),bounds=(lo,hi),max_nfev=80);q=fit.x;points.append(q.copy());errors.append(float(abs(descriptors(q)-target).max()))
   paths[key]=np.asarray(points);report['reference'][key]={'joint_waypoints_rad':np.asarray(points).tolist(),'max_descriptor_error_m':max(errors)};save()
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=1;cfg.sim.device='cuda:1';cfg.seed=42;cfg.target_forward_velocity=.2;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01
 env=ns['Humanoid6DofEnv'](cfg=cfg)
 for side in (0,):
  for clearance in (.015,):
   path=paths[f'{side}_{clearance}']
   for duration in (.40,):
    for gravity in ('adaptive',):
     env._nominal_effort.zero_();env.reset();env._gait_phase[:]=0
     initial=env.robot.data.body_link_pos_w[0,env._feet_ids,:].detach().cpu().numpy()
     env._nominal_effort[:]=torch.tensor(np.clip(ff,-7.5,7.5) if gravity else np.zeros(6),device=env.device,dtype=torch.float32)
     rows=[];previous_contact=False;grounded=False;air=0;max_air_height=0.;max_air_time=0.;landing=False;landing_run=best_landing_run=0;success=False
     for step in range(round((.15+duration+1.)/env.step_dt)):
      t=(step+1)*env.step_dt;phase=float(np.clip((t-.15)/duration,0,1));index=phase*8;left=min(int(index),7);alpha=index-left;q=path[left]*(1-alpha)+path[left+1]*alpha
      action=torch.tensor(((q-nom)/.25)[None,:],device=env.device,dtype=torch.float32)
      if gravity=='adaptive':
       q_actual=env.robot.data.joint_pos[0,env._joint_ids].detach().cpu().numpy()
       quat=env.robot.data.root_quat_w[0].detach().cpu().numpy();rotation=Rotation.from_quat(np.roll(quat,-1)).as_matrix()
       root=env.robot.data.root_pos_w[0].detach().cpu().numpy()
       contact=torch.stack([sensor.data.contact_pos_w[0,0,0,:] for sensor in env._foot_sensors]).detach().cpu().numpy()-root
       loads=np.array([max(0,float(sensor.data.force_matrix_w[0,0,0,2].item())) for sensor in env._foot_sensors])
       shares=loads/loads.sum() if loads.sum()>10 else np.array([.5,.5])
       if not np.isfinite(contact).all():contact=None
       requested,_=double_support_torques(kin,names,q_actual,rotation,shares,contact_points=contact)
       current=env._nominal_effort[0].detach().cpu().numpy();updated=current+.2*(np.clip(requested,-7.5,7.5)-current)
       env._nominal_effort[:]=torch.tensor(updated,device=env.device,dtype=torch.float32)
      _,_,terminated,truncated,_=env.step(action)
      keys=list(env._eval_snapshot);values=torch.stack([env._eval_snapshot[k][0].float() for k in keys]).detach().cpu().tolist();row=dict(zip(keys,values))
      positions=env.robot.data.body_link_pos_w[0,env._feet_ids,:].detach().cpu().numpy()
      # Position data are post-reset after termination: use them only in nonterminal samples.
      terminal=bool(terminated[0] or truncated[0]);contact=bool(row[f'foot/{side}/contact']);other=bool(row[f'foot/{1-side}/contact'])
      height=row[f'foot/{side}/exact_sole_height_m'];safe=not terminal and row['tilt_deg']<25 and row['height_m']>.26
      advance=float(positions[side,0]-initial[side,0]) if not terminal else None
      lead=float(positions[side,0]-positions[1-side,0]) if not terminal else None
      if contact:grounded=True
      if not contact and grounded:
       air+=env.step_dt;max_air_height=max(max_air_height,height);max_air_time=max(max_air_time,air)
      touchdown=contact and not previous_contact and grounded
      valid_touchdown=bool(touchdown and air>=.05 and max_air_height>=.008 and safe and other and advance is not None and advance>=.01 and lead>=.005)
      if valid_touchdown:landing=True
      if contact:air=0
      landing_run=landing_run+1 if landing and contact and other and safe else 0
      best_landing_run=max(best_landing_run,landing_run)
      if best_landing_run*env.step_dt>=.05-1e-6:success=True
      if not contact:landing=False
      previous_contact=contact
      row.update(time_s=t,reference_phase=phase,swing_foot_advance_m=advance,swing_foot_lead_m=lead,valid_forward_touchdown=valid_touchdown,post_landing_both_contact_s=landing_run*env.step_dt)
      rows.append(row)
      if max(abs(v) for k,v in row.items() if k.startswith('joint/') and k.endswith('/torque_nm'))>7.5001:raise RuntimeError('Torque cap exceeded')
      if terminal:break
     entry={'swing_side':side,'clearance_m':clearance,'swing_duration_s':duration,'gravity_compensation':gravity,'duration_s':len(rows)*env.step_dt,
      'max_air_time_s':max_air_time,'max_air_sole_height_m':max_air_height,'valid_touchdowns':sum(v['valid_forward_touchdown'] for v in rows),
      'best_post_landing_both_contact_s':best_landing_run*env.step_dt,'successful_short_step':success,
      'termination':{k:bool(rows[-1][k]) for k in ('height_fail','tilt_fail','knee_fail','timeout')}}
     label=f'side_{side}_clearance_{clearance}_time_{duration}_gravity_{gravity}';(OUT/(label+'.json')).write_text(json.dumps(rows,indent=2));report['cases'].append(entry);save();print('RESULT',json.dumps(entry),flush=True)
 env.close()
except Exception:
 import traceback
 traceback.print_exc();raise
finally:
 save();app.close()
