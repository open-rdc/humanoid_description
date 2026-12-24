"""Slow bilateral load transfer: geometric candidates and motor-limited tests.

Search permits the stance sole to roll onto its edge rather than locking its
orientation flat. Kinematic fit is not evidence of stable contact or a path.
"""
from pathlib import Path
import sys,json,runpy,traceback,math
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull,QhullError
USE_FEEDFORWARD=len(sys.argv)>1 and sys.argv[1]=='feedforward'
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/diagnostics/quasistatic_support';OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','compact','--num_envs','1','--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/quasistatic_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='quasistatic_environment');app=ns['simulation_app']
import torch
from humanoid_kinematics import HumanoidKinematics
from humanoid_support_gravity import double_support_torques
from isaaclab.utils.math import quat_apply
kin=HumanoidKinematics(ns['USD_PATH']);names=ns['CONTROLLED_JOINTS'];nom=np.array([ns['NOMINAL_JOINT_POS'][n] for n in names]);rng=np.random.default_rng(42)
physical=np.array([[kin.stage.GetPrimAtPath('/World/HumanoidRobot/joints/'+n).GetAttribute('physics:'+a+'Limit').Get() for a in ('lower','upper')] for n in names])*math.pi/180
_,initial_com,initial_feet=kin.evaluate(dict(zip(names,nom)))
report={'scope':'No learning, no model/mass/gain/torque-limit changes. Search permits stance-foot edge contact and upright torso. New diagnostic command ranges are explicitly distinguished from existing +/-0.25rad commands. Every transition begins at an original grounded bank pose and uses only joint motor targets; no root teleport after reset or external wrench. Negative finite searches do not prove impossibility.','geometry':[],'trials':[]}
def save():(OUT/('feedforward_transition_report.json' if USE_FEEDFORWARD else 'report.json')).write_text(json.dumps(report,indent=2))

def describe(q,side):
 _,com,feet=kin.evaluate(dict(zip(names,q)))
 low=feet[side][feet[side][:,2]<=feet[side][:,2].min()+.002]
 center=low[:,:2].mean(0)
 root_z=-feet[side][:,2].min()+.001
 other_height=feet[1-side][:,2].min()+root_z
 required,residual=double_support_torques(kin,names,q,np.eye(3),(.9,.1) if side==0 else (.1,.9))
 margin=None
 if len(low)>=3:
  try:margin=float(-(ConvexHull(low[:,:2]).equations[:,:2]@com[:2]+ConvexHull(low[:,:2]).equations[:,2]).max())
  except QhullError:pass
 return com,center,root_z,other_height,required,residual,margin

try:
 for mode in (() if USE_FEEDFORWARD else ('current_command','physical_range')):
  lo,hi=(np.maximum(physical[:,0]+.001,nom-.25),np.minimum(physical[:,1]-.001,nom+.25)) if mode=='current_command' else (physical[:,0]+.001,physical[:,1]-.001)
  for side in (0,1):
   def residual(q):
    com,center,root_z,other_h,tau,wrench,margin=describe(q,side)
    return np.r_[(com[:2]-center)/.01,(other_h-.002)/.008,
       max(0,.28-root_z)/.01,np.maximum(np.abs(tau)-7.3,0)/2.,(q-nom)*.01]
   options=[]
   starts=[np.clip(nom,lo+1e-6,hi-1e-6)]+[rng.uniform(lo,hi) for _ in range(4)]
   for start in starts:
    fit=least_squares(residual,start,bounds=(lo,hi),max_nfev=120,diff_step=1e-4)
    options.append((float(np.linalg.norm(residual(fit.x))),fit.x))
   score,q=min(options,key=lambda x:x[0]);com,center,z,h,tau,wrench,margin=describe(q,side)
   entry={'mode':mode,'support_side':side,'score':score,'q_rad':q.tolist(),'q_deg':np.rad2deg(q).tolist(),'com_minus_lowest_contact_center_xy_m':(com[:2]-center).tolist(),'root_height_m':z,'opposite_foot_height_m':h,'projected_contact_margin_m':margin,'estimated_static_motor_torques_nm':tau.tolist(),'max_estimated_torque_nm':float(abs(tau).max()),'estimated_unbalanced_contact_moment_nm':wrench.tolist(),'within_current_command_range':bool((abs(q-nom)<=.25001).all())}
   report['geometry'].append(entry);save();print('SUPPORT GEOMETRY',json.dumps(entry),flush=True)
 if USE_FEEDFORWARD:
  report['geometry']=json.loads((OUT/'report.json').read_text())['geometry']
  report['scope']+=' This follow-up uses planned static motor feedforward, not external body support.'
 # All tests start from the same four original grounded bank states per side.
 cases=[]
 for side in (0,1):
  cases.append({'label':'nominal_hold','side':side,'q':nom,'ramp_s':.8,'scale':np.full(6,.25)})
  for mode in (('physical_range',) if USE_FEEDFORWARD else ('current_command','physical_range')):
   q=np.array(next(x for x in report['geometry'] if x['mode']==mode and x['support_side']==side)['q_rad'])
   scale=np.maximum(.25,np.abs(q-nom)+.001)
   for ramp in (.6,1.2):cases.append({'label':mode,'side':side,'q':q,'ramp_s':ramp,'scale':scale})
 entries=[(case,state) for case in cases for state in (0,2,4,6)]
 N=len(entries)
 class MeasureEnv(ns['Humanoid6DofEnv']):
  def _get_dones(self):
   result=super()._get_dones();d=self.robot.data
   com=(d.body_com_pos_w*self._body_mass_weights).sum(1);vel=(d.body_com_lin_vel_w*self._body_mass_weights).sum(1)
   self._eval_snapshot.update(probe_com_x_m=com[:,0]-self.scene.env_origins[:,0],probe_com_y_m=com[:,1]-self.scene.env_origins[:,1],probe_com_vx_m_s=vel[:,0].clone(),probe_com_vy_m_s=vel[:,1].clone(),probe_root_vz_m_s=d.root_lin_vel_w[:,2].clone(),probe_angular_speed_rad_s=d.root_ang_vel_b.norm(dim=1))
   return result
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=N;cfg.sim.device='cuda:1';cfg.seed=42;cfg.episode_length_s=4.;cfg.target_forward_velocity=.05;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01
 env=MeasureEnv(cfg=cfg);env.reset();ids=torch.arange(N,device=env.device);indices=torch.tensor([state for case,state in entries],device=env.device)
 env._reset_idx(ids);env._landing_task.reset(ids,state_indices=indices);env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.physics_dt)
 env._action_scale=torch.tensor(np.array([c['scale'] for c,state in entries]),device=env.device,dtype=torch.float32)
 target=torch.tensor(np.array([(c['q']-nom)/c['scale'] for c,state in entries]),device=env.device,dtype=torch.float32)
 ramps=torch.tensor([c['ramp_s'] for c,state in entries],device=env.device)
 active=np.ones(N,dtype=bool);rows=[[] for _ in entries];weight=kin.mass*9.81
 keys=['height_m','tilt_deg','height_fail','tilt_fail','knee_fail','probe_com_x_m','probe_com_y_m','probe_com_vx_m_s','probe_com_vy_m_s','probe_root_vz_m_s','probe_angular_speed_rad_s']
 keys += [f'foot/{i}/{k}' for i in (0,1) for k in ('contact','normal_force_z_n','slip_m_s','exact_sole_height_m')]
 keys += [f'joint/{name}/{field}' for name in names for field in ('position_rad','target_rad','torque_nm')]
 if USE_FEEDFORWARD:
  tables={}
  for side in (0,1):
   goal=np.array(next(x for x in report['geometry'] if x['mode']=='physical_range' and x['support_side']==side)['q_rad'])
   table=[]
   for fraction in np.linspace(0,1,61):
    q=nom+(goal-nom)*fraction;_,com,feet=kin.evaluate(dict(zip(names,q)))
    low=np.array([p[p[:,2]<=p[:,2].min()+.002].mean(0) for p in feet]);d=low[0,:2]-low[1,:2]
    share=float(np.clip(np.dot(com[:2]-low[1,:2],d)/np.dot(d,d),0,1))
    tau,_=double_support_torques(kin,names,q,np.eye(3),(share,1-share),contact_points=low)
    table.append(np.clip(tau,-7.5,7.5))
   tables[side]=np.array(table)
 for step in range(180):
  t=(step+1)*env.step_dt;u=(t/ramps).clamp(0,1);blend=u*u*(3-2*u)
  if USE_FEEDFORWARD:
   b=blend.cpu().numpy();torques=[]
   for i,(case,state) in enumerate(entries):
    index=b[i]*60;left=min(int(index),59);a=index-left
    torques.append((1-a)*tables[case['side']][left]+a*tables[case['side']][left+1] if case['label']!='nominal_hold' else tables[case['side']][0])
   env._nominal_effort[:]=torch.tensor(np.array(torques),device=env.device,dtype=torch.float32)
  _,reward,terminated,truncated,_=env.step(target*blend[:,None])
  done=terminated|truncated
  assert torch.isfinite(reward).all() and not env.robot.permanent_wrench_composer.active
  values=torch.stack([env._eval_snapshot[k].float() for k in keys],1).cpu().numpy()
  for i in range(N):
   if active[i]:rows[i].append(dict(zip(keys,values[i].tolist())))
  active &= ~done.cpu().numpy().astype(bool)
  if not active.any():break
 for i,(c,state) in enumerate(entries):
  samples=rows[i];side=c['side'];run=best=0;safe_shares=[];peak=0.;saturation=0;loaded_frames=0
  for k,x in enumerate(samples):
   total=sum(x[f'foot/{j}/normal_force_z_n'] for j in (0,1));load=x[f'foot/{side}/normal_force_z_n'];other=x[f'foot/{1-side}/normal_force_z_n'];share=load/max(1,total)
   physical_fail=any(x[k] for k in ('height_fail','tilt_fail','knee_fail'))
   safe=(not physical_fail and x['height_m']>=.28 and x['tilt_deg']<20 and abs(x['probe_root_vz_m_s'])<.05 and x['probe_angular_speed_rad_s']<.75 and x[f'foot/{side}/slip_m_s']<=.03 and x[f'foot/{1-side}/exact_sole_height_m']<=.003 and total>=.8*weight)
   success=safe and share>=.85 and load>=.75*weight and other<=.15*weight
   run=run+1 if success else 0;best=max(best,run)
   if safe:safe_shares.append(share)
   knee=names[4+side];err=math.degrees(x[f'joint/{knee}/position_rad']-x[f'joint/{knee}/target_rad'])
   tau=abs(x[f'joint/{knee}/torque_nm']);peak=max(peak,max(abs(x[f'joint/{n}/torque_nm']) for n in names));assert peak<=7.5001
   if load>=.5*weight:loaded_frames+=1;saturation+=tau>=7.49
   x.update(time_s=(k+1)/60,support_load_share=share,support_knee_error_deg=err,safe_near_ground=safe,qualified_support=success)
  entry={'label':c['label'],'side':side,'state_index':state,'ramp_s':c['ramp_s'],'duration_s':len(samples)/60,'best_support_hold_s':best/60,'support_success':best>=12,'max_safe_support_share':max(safe_shares) if safe_shares else None,'loaded_knee_saturation_fraction':saturation/max(1,loaded_frames),'max_motor_torque_nm':peak,'command_scale_rad':c['scale'].tolist(),'samples':samples}
  report['trials'].append(entry)
 report['summary']=[]
 for case in cases:
  sub=[x for x in report['trials'] if x['label']==case['label'] and x['side']==case['side'] and x['ramp_s']==case['ramp_s']]
  result={'label':case['label'],'side':case['side'],'ramp_s':case['ramp_s'],'successes':sum(x['support_success'] for x in sub),'trials':len(sub),'best_support_hold_s':max(x['best_support_hold_s'] for x in sub),'mean_duration_s':float(np.mean([x['duration_s'] for x in sub])),'max_safe_support_share':max((x['max_safe_support_share'] for x in sub if x['max_safe_support_share'] is not None),default=None)}
  report['summary'].append(result);print('SUPPORT TRIAL',json.dumps(result),flush=True)
 if USE_FEEDFORWARD:
  (OUT/'feedforward_transition_report.json').write_text(json.dumps(report,indent=2))
 else:save()
 env.close()
except Exception:traceback.print_exc();raise
finally:app.close()
