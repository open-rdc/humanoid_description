"""Choose a modest bent-knee reset pose for the approved model, without editing it."""
from pathlib import Path
import json
from isaaclab.app import AppLauncher
app=AppLauncher(headless=True,device='cuda:0',kit_args='--/renderer/multiGpu/enabled=false').app
import numpy as np
from scipy.optimize import least_squares
from humanoid_kinematics import HumanoidKinematics
root=Path(__file__).resolve().parents[1]
exp=root/'experiments/g1_walk_v1'
usd=exp/'model/usd/humanoid_joint24_original_preview.usda'
kin=HumanoidKinematics(str(usd))
names=['left_hip_motor_joint2','right_hip_motor_joint2','left_leg_joint2','right_leg_joint2','left_leg_joint18','right_leg_joint18']
# This is only an initial pose. No motor or physical joint limits are changed.
def evaluate(q):
    angles=dict(zip(names,map(float,q)))
    poses,com,feet=kin.evaluate(angles)
    soles=[p[p[:,2]<=p[:,2].min()+0.002] for p in feet]
    centers=np.array([p.mean(axis=0) for p in soles])
    return poses,com,feet,soles,centers

bottom_points=[p[p[:,2]<=p[:,2].min()+0.001] for p in kin.foot_points]
def residual(q):
    poses,com,feet,soles,centers=evaluate(q)
    center=centers.mean(axis=0)
    flat=[]
    for name,p in zip(('RP_Calf_Foot','RP_Calf_Foot2'),bottom_points):
        m=poses['/World/HumanoidRobot/'+name]
        z=(p@m[:3,:3].T+m[:3,3])[:,2]
        flat.append(20*np.std(z))
    height=-min(p[:,2].min() for p in feet)
    return np.array([40*(com[0]-center[0]),25*(com[1]-center[1]),
        40*(feet[0][:,2].min()-feet[1][:,2].min()),*flat,
        0.15*(q[4]-.20),0.15*(q[5]-.20),0.05*q[0],0.05*q[1],
        0.05*(q[2]+q[3]),0.05*(q[4]-q[5]),5*max(0,.28-height)])

bounds=([-0.20,-0.20,-0.80,-0.80,0.05,0.05],[0.20,0.20,0.80,0.80,0.55,0.55])
seeds=[[0,0,-.2,.2,.2,.2],[0,0,.2,-.2,.2,.2],[0,0,0,0,.15,.15]]
solutions=[least_squares(residual,seed,bounds=bounds,max_nfev=250,xtol=1e-9,ftol=1e-9,gtol=1e-9) for seed in seeds]
solution=min(solutions,key=lambda s:np.linalg.norm(s.fun))
q=solution.x;_,com,feet,soles,centers=evaluate(q)
height=.001-min(p[:,2].min() for p in feet)
stance={'description':'Fresh G1-inspired walking reset pose on the approved model; joint limits and model unchanged',
 'joint_positions':dict(zip(names,map(float,q))),'model':str(usd),'nominal_waist_height_m':height,
 'com_relative_to_waist':com.tolist(),'sole_centers_relative_to_waist':centers.tolist(),
 'initial_foot_clearance_m':0.001,'com_to_support_center_xy_m':(com-centers.mean(axis=0))[:2].tolist(),
 'optimization_residual':float(np.linalg.norm(solution.fun))}
(exp/'stance.json').write_text(json.dumps(stance,indent=2)+'\n')
print('G1 INITIAL POSE:',json.dumps(stance),flush=True)
app.close()
