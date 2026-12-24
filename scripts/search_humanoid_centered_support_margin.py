"""No learning or model edits: geometric support search and free-base PD probes."""
from pathlib import Path
import sys,runpy,json,math,time
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/diagnostics/support_margin_centered_search'
OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','phase','--num_envs','1',
 '--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/support_probe_unused.json',
 '--kit_args=--/renderer/multiGpu/enabled=false']
sys.path.insert(0,str(ROOT/"scripts"))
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
 'scope':'All candidates reserve at least 3 or 5 degrees of the unchanged command range. Geometric candidates do not establish dynamic balance. Free base, no external forces, no gravity compensation, unchanged gains/limits. Negative trials do not prove impossibility.'}
def save(): (OUT/'report.json').write_text(json.dumps(report,indent=2))

def evaluate(q,side):
 angles=q[:6]
 poses,com,feet=kin.evaluate(dict(zip(names,angles)))
 support=poses['/World/HumanoidRobot/'+foot_names[side]]
 reference=initial['/World/HumanoidRobot/'+foot_names[side]]
 rot=Rotation.from_euler('xy',q[6:8]).as_matrix()
 anchor=reference[:3,3]+np.array([0,0,height-.001])
 trans=anchor-rot@support[:3,3]
 world=[v@rot.T+trans for v in feet]
 trans[2]-=world[side][:,2].min()
 world=[v@rot.T+trans for v in feet];com=rot@com+trans
 sole=world[side][world[side][:,2] <= world[side][:,2].min()+.002]
 center=sole[:,:2].mean(axis=0)
 tilt=math.acos(np.clip(rot[2,2],-1,1))
 return com,world,center,tilt,rot,trans,sole

def candidate(q,side):
 com,feet,center,tilt,rot,trans,sole=evaluate(q,side)
 hull=ConvexHull(sole[:,:2]);margin=-(hull.equations[:,:2]@com[:2]+hull.equations[:,2]).max()
 torques=[]
 for i in range(6):
  dq=np.zeros(len(q));dq[i]=1e-5
  torques.append(-kin.mass*9.81*(evaluate(q+dq,side)[0][2]-evaluate(q-dq,side)[0][2])/2e-5)
 return {'q_rad':q[:6].tolist(),'q_deg':np.rad2deg(q[:6]).tolist(),'root_roll_pitch_deg':np.rad2deg(q[6:8]).tolist(),'com_to_support_center_xy_m':(com[:2]-center).tolist(),
  'com_support_polygon_margin_m':float(margin),'swing_sole_height_m':float(feet[1-side][:,2].min()),
  'body_tilt_deg':math.degrees(tilt),'root_xyz':trans.tolist(),'root_quat_wxyz':np.roll(Rotation.from_matrix(rot).as_quat(),1).tolist(),
  'gravity_torque_estimate_nm':torques,'max_gravity_torque_estimate_nm':max(abs(v) for v in torques),
  'note':'Supporting sole allowed to rock; root roll/pitch searched within 20 deg; finite difference with root rotation held fixed. No dynamic guarantee.'}

try:
 for side in (0,1):
  for reserve_deg in (3.0,5.0):
   mode=f'reserve_{reserve_deg:g}deg'
   base_lo=np.maximum(limits[:,0],nom-.25);base_hi=np.minimum(limits[:,1],nom+.25)
   reserve=math.radians(reserve_deg)
   lo,hi=base_lo+reserve,base_hi-reserve
   lo=np.r_[lo,[-.34906585,-.34906585]];hi=np.r_[hi,[.34906585,.34906585]]
   def residual(q):
    com,feet,center,tilt,_,_,_=evaluate(q,side)
    return np.r_[(com[:2]-center)/.002,min(0.,feet[1-side][:,2].min()-.008)/.01,
                 max(0.,feet[1-side][:,2].min()-.04)/.01,
                 max(0,tilt-math.radians(20))/.05,(q[:6]-nom)*.02]
   results=[]
   for start in [np.clip(np.r_[nom,[0.,0.]],lo+1e-8,hi-1e-8)]+[rng.uniform(lo,hi) for _ in range(15)]:
    fit=least_squares(residual,start,bounds=(lo,hi),max_nfev=120)
    results.append((float(np.linalg.norm(residual(fit.x))),fit.x))
   score,q=min(results,key=lambda x:x[0]);result=candidate(q,side);result['fit_score']=score
   result['reserved_angle_deg']=reserve_deg
   result['minimum_command_margin_deg']=float(np.rad2deg(np.minimum(q[:6]-base_lo,base_hi-q[:6])).min())
   report['geometry'][f'{foot_names[side]}_{mode}']=result;save()
   print('GEOMETRY',foot_names[side],mode,json.dumps(result),flush=True)
finally:
 save();app.close()
