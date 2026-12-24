"""No learning or model edits: geometric support search and free-base PD probes."""
from pathlib import Path
import sys,runpy,json,math,time
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/diagnostics/support_transfer'
OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','phase','--num_envs','1',
 '--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/support_probe_unused.json',
 '--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='support_probe_environment')
app=ns['simulation_app']
import torch
from humanoid_kinematics import HumanoidKinematics
kin=HumanoidKinematics(ns['USD_PATH']);names=ns['CONTROLLED_JOINTS'];nom=np.array([ns['NOMINAL_JOINT_POS'][n] for n in names])
limits=np.array([[kin.stage.GetPrimAtPath('/World/HumanoidRobot/joints/'+n).GetAttribute('physics:'+a+'Limit').Get()
                  for a in ('lower','upper')] for n in names])*math.pi/180
initial,_,initial_feet=kin.evaluate(dict(zip(names,nom)))
height=ns['START_HEIGHT'];foot_names=('RP_Calf_Foot','RP_Calf_Foot2');rng=np.random.default_rng(42)
report={'model':ns['USD_PATH'],'motor_torque_limit_nm':7.5,'joint_names':names,'nominal_q_rad':nom.tolist(),
 'action_amplitude_rad':[.25]*6,'physical_limits_rad':limits.tolist(),'geometry':{},'physics':[],
 'scope':'Geometric candidates do not establish dynamic balance. Free base, no external forces, no gravity compensation, unchanged gains/limits. Negative trials do not prove impossibility.'}
def save(): (OUT/'report.json').write_text(json.dumps(report,indent=2))

def evaluate(q,side):
 poses,com,feet=kin.evaluate(dict(zip(names,q)))
 support=poses['/World/HumanoidRobot/'+foot_names[side]]
 reference=initial['/World/HumanoidRobot/'+foot_names[side]]
 rot=reference[:3,:3]@support[:3,:3].T
 anchor=reference[:3,3]+np.array([0,0,height-.001])
 trans=anchor-rot@support[:3,3]
 com=rot@com+trans;world=[v@rot.T+trans for v in feet]
 sole=world[side][world[side][:,2] <= world[side][:,2].min()+.002]
 center=sole[:,:2].mean(axis=0)
 tilt=math.acos(np.clip(rot[2,2],-1,1))
 return com,world,center,tilt,rot,trans,sole

def candidate(q,side):
 com,feet,center,tilt,rot,trans,sole=evaluate(q,side)
 hull=ConvexHull(sole[:,:2]);margin=-(hull.equations[:,:2]@com[:2]+hull.equations[:,2]).max()
 torques=[]
 for i in range(6):
  dq=np.zeros(6);dq[i]=1e-5
  torques.append(-kin.mass*9.81*(evaluate(q+dq,side)[0][2]-evaluate(q-dq,side)[0][2])/2e-5)
 return {'q_rad':q.tolist(),'q_deg':np.rad2deg(q).tolist(),'com_to_support_center_xy_m':(com[:2]-center).tolist(),
  'com_support_polygon_margin_m':float(margin),'swing_sole_height_m':float(feet[1-side][:,2].min()),
  'body_tilt_deg':math.degrees(tilt),'root_xyz':trans.tolist(),'root_quat_wxyz':np.roll(Rotation.from_matrix(rot).as_quat(),1).tolist(),
  'gravity_torque_estimate_nm':torques,'max_gravity_torque_estimate_nm':max(abs(v) for v in torques),
  'note':'Potential-energy finite difference with supporting foot pose constrained; no contact/collision feasibility guarantee.'}

try:
 for side in (0,1):
  for mode in ('current_action_range','full_joint_range'):
   lo,hi=(np.maximum(limits[:,0],nom-.25),np.minimum(limits[:,1],nom+.25)) if mode=='current_action_range' else (limits[:,0],limits[:,1])
   def residual(q):
    com,feet,center,tilt,_,_,_=evaluate(q,side)
    return np.r_[(com[:2]-center)/.01,(feet[1-side][:,2].min()-.012)/.01,
                 max(0,tilt-math.radians(20))/.05,(q-nom)*.02]
   results=[]
   for start in [np.clip(nom,lo+1e-8,hi-1e-8)]+[rng.uniform(lo,hi) for _ in range(3)]:
    fit=least_squares(residual,start,bounds=(lo,hi),max_nfev=120)
    results.append((float(np.linalg.norm(residual(fit.x))),fit.x))
   score,q=min(results,key=lambda x:x[0]);result=candidate(q,side);result['fit_score']=score
   report['geometry'][f'{foot_names[side]}_{mode}']=result;save()
   print('GEOMETRY',foot_names[side],mode,json.dumps(result),flush=True)
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=1;cfg.sim.device='cuda:1';cfg.seed=42
 cfg.target_forward_velocity=.2;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01
 env=ns['Humanoid6DofEnv'](cfg=cfg)
 mass=env.robot.root_physx_view.get_masses()[0]
 from isaaclab.utils.math import quat_apply
 from humanoid_diagnostics import foot_collision_geometry
 vertices,_=foot_collision_geometry(ns['USD_PATH']);vertices=[torch.tensor(v,device=env.device,dtype=torch.float32) for v in vertices]
 cases=[('nominal_hold',0,nom,'transition',.8)]
 for side in (0,1):
  q=np.array(report['geometry'][f'{foot_names[side]}_current_action_range']['q_rad'])
  for duration in (.4,.8,1.2):cases.append((f'support_{side}_shift_{duration}',side,q,'transition',duration))
  cases.append((f'support_{side}_candidate_hold',side,q,'candidate_hold',.8))
 for label,side,q,mode,duration in cases:
  env.reset();env._gait_phase[:]=0
  if mode=='candidate_hold':
   pose=report['geometry'][f'{foot_names[side]}_current_action_range']
   root=env.robot.data.default_root_state.clone();root[:,:3]=torch.tensor(pose['root_xyz'],device=env.device)+env.scene.env_origins
   root[:,3:7]=torch.tensor(pose['root_quat_wxyz'],device=env.device);root[:,7:]=0
   j=env.robot.data.default_joint_pos.clone();j[:,env._joint_ids]=torch.tensor(q,device=env.device,dtype=j.dtype)
   env.robot.write_root_state_to_sim(root);env.robot.write_joint_state_to_sim(j,torch.zeros_like(j));env._joint_targets[:]=j[:,env._joint_ids]
   env.actions[:]=torch.tensor((q-nom)/.25,device=env.device,dtype=env.actions.dtype)
   env.scene.update(env.physics_dt)
  samples=[];consecutive=best=0
  for step in range(180):
   elapsed=(step+1)*env.step_dt;blend=1. if mode=='candidate_hold' else min(1.,elapsed/duration);blend=blend*blend*(3-2*blend)
   action=torch.tensor(((q-nom)/.25*blend)[None,:],device=env.device,dtype=torch.float32)
   _,_,terminated,truncated,_=env.step(action)
   snap={k:v[0].item() for k,v in env._eval_snapshot.items()}
   forces=[snap[f'foot/{i}/normal_force_z_n'] for i in (0,1)]
   valid=(snap[f'foot/{side}/contact'] and not snap[f'foot/{1-side}/contact']
          and snap[f'foot/{1-side}/exact_sole_height_m']>=.008 and forces[side]>=kin.mass*9.81*.7
          and snap['tilt_deg']<20 and not (terminated[0] or truncated[0]))
   consecutive=consecutive+1 if valid else 0;best=max(best,consecutive)
   snap.update(time_s=elapsed,blend=blend,single_support_success=bool(valid));samples.append(snap)
   if terminated[0] or truncated[0]: break
  entry={'case':label,'support_side':side,'mode':mode,'shift_duration_s':duration,'duration_s':len(samples)*env.step_dt,
   'best_valid_single_support_s':best*env.step_dt,'terminated':bool(terminated[0]),'truncated':bool(truncated[0]),
   'last_state':samples[-1],'max_abs_applied_torque_nm':max(abs(v) for row in samples for k,v in row.items() if k.startswith('joint/') and k.endswith('/torque_nm'))}
  report['physics'].append(entry);(OUT/(label+'.json')).write_text(json.dumps(samples,indent=2));save();print('PHYSICS',json.dumps(entry),flush=True)
 env.close()
finally:
 save();app.close()
