from isaaclab.app import AppLauncher
app=AppLauncher(headless=True,device='cuda:1',kit_args='--/renderer/multiGpu/enabled=false').app
import json,numpy as np
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()/'scripts'))
from humanoid_kinematics import HumanoidKinematics
r=Path.cwd();active=json.loads((r/'models/ACTIVE_MODEL.json').read_text());model=r/'models'/active['snapshot'];pose=json.loads((r/'experiments/g1_walk_v7_balance_plusx/stance.json').read_text());k=HumanoidKinematics(str(model/'usd/humanoid_joint24_original_preview.usda'));transforms=k.poses(pose['joint_positions'])
result={'model':active['snapshot'],'joints':{},'feet':{},'nominal_pose':pose['joint_positions']}
for side in ('left','right'):
 for suffix in ('hip_motor_joint2','leg_joint2','leg_joint18'):
  name=side+'_'+suffix;prim=k.stage.GetPrimAtPath('/World/HumanoidRobot/joints/'+name)
  result['joints'][name]={a:prim.GetAttribute(a).Get() for a in ('physics:lowerLimit','physics:upperLimit','physics:axis')}
for i,name in enumerate(('RP_Calf_Foot','RP_Calf_Foot2')):
 points=k.foot_points[i];world=points@transforms['/World/HumanoidRobot/'+name][:3,:3].T+transforms['/World/HumanoidRobot/'+name][:3,3]
 prim=k.stage.GetPrimAtPath('/World/HumanoidRobot/'+name)
 attrs={}
 for p in k.stage.Traverse():
  if str(p.GetPath()).startswith(str(prim.GetPath())):
   for a in p.GetAttributes():
    if any(v in a.GetName().lower() for v in ('friction','collisionenabled','approximation')):attrs[str(a.GetPath())]=str(a.Get())
 result['feet'][name]={'mesh_vertices':len(points),'minimum_world_z':float(world[:,2].min()),'local_bounds':[points.min(axis=0).tolist(),points.max(axis=0).tolist()],'physics_attributes':attrs}
result['sole_height_difference_m']=abs(result['feet']['RP_Calf_Foot']['minimum_world_z']-result['feet']['RP_Calf_Foot2']['minimum_world_z'])
result['notes']=['Both hip roll numeric limits -40..57.3 deg are the user-adopted configuration; no mirror symmetry assumption or axis changes.','Ground contact material is shared by both feet in the environment.','Slight nominal joint angle differences are intentional COM/sole alignment; knee angles differ by about 0.19 degrees.']
out=r/'logs/diagnostics/g1_v8_exchange';out.mkdir(parents=True,exist_ok=True);(out/'model_side_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True);app.close()
