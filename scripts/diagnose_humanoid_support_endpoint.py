"""Endpoint-only test: initialize at geometric support pose, not a path proof."""
from pathlib import Path
import sys,json,runpy,traceback,math
import numpy as np
RECORD=len(sys.argv)>1 and sys.argv[1]=='record'
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/diagnostics/quasistatic_support';source=json.loads((OUT/'report.json').read_text())
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','compact','--num_envs','1','--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/support_endpoint_unused.json','--kit_args=--/renderer/multiGpu/enabled=false --/renderer/activeGpu=1']
if RECORD:sys.argv+=['--enable_cameras']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='support_endpoint_environment');app=ns['simulation_app']
import torch
from humanoid_kinematics import HumanoidKinematics
from humanoid_support_gravity import double_support_torques
from humanoid_support_probe import support_qualified
kin=HumanoidKinematics(ns['USD_PATH']);names=ns['CONTROLLED_JOINTS'];nom=np.array([ns['NOMINAL_JOINT_POS'][n] for n in names]);_,_,nomfeet=kin.evaluate(dict(zip(names,nom)))
entries=[(side,bias) for side in (0,1) for bias in (False,True)]
report={'scope':'Endpoint-only initialization at the geometric support pose; NOT evidence that the robot can reach it from bilateral stance. Root/joints written only during reset, then free-base motor control. Compare original PD with and without static motor gravity feedforward, still total <=7.5Nm. No external support.','cases':[]}
class MeasureEnv(ns['Humanoid6DofEnv']):
 def _get_dones(self):
  result=super()._get_dones();d=self.robot.data
  self._eval_snapshot.update(probe_root_vz_m_s=d.root_lin_vel_w[:,2].clone(),probe_angular_speed_rad_s=d.root_ang_vel_b.norm(dim=1))
  return result
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=4;cfg.sim.device='cuda:1';cfg.seed=42;cfg.episode_length_s=4;cfg.target_forward_velocity=.05;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01
 cfg.viewer.resolution=(800,720)
 env=MeasureEnv(cfg=cfg,render_mode='rgb_array' if RECORD else None);env.reset();ids=torch.arange(4,device=env.device)
 targets=[];scales=[];static=[]
 for i,(side,bias) in enumerate(entries):
  candidate=next(x for x in source['geometry'] if x['mode']=='physical_range' and x['support_side']==side)
  q=np.array(candidate['q_rad']);_,com,feet=kin.evaluate(dict(zip(names,q)))
  low=[p[p[:,2]<=p[:,2].min()+.002].mean(0) for p in feet]
  original=nomfeet[side][nomfeet[side][:,2]<=nomfeet[side][:,2].min()+.002].mean(0)
  trans=np.r_[original[:2]-low[side][:2],candidate['root_height_m']]
  dxy=low[0][:2]-low[1][:2];share=float(np.clip(np.dot(com[:2]-low[1][:2],dxy)/np.dot(dxy,dxy),0,1))
  tau,residual=double_support_torques(kin,names,q,np.eye(3),(share,1-share),contact_points=np.array(low))
  static.append({'side':side,'feedforward':bias,'estimated_left_share':share,'estimated_motor_torques_nm':tau.tolist(),'unbalanced_moment_nm':residual.tolist()})
  index=torch.tensor([i],device=env.device)
  root=env.robot.data.default_root_state[i:i+1].clone();root[:,:3]=torch.tensor(trans,device=env.device)+env.scene.env_origins[i];root[:,3:7]=torch.tensor([1.,0,0,0],device=env.device);root[:,7:]=0
  joint=env.robot.data.default_joint_pos[i:i+1].clone();joint[:,env._joint_ids]=torch.tensor(q,device=env.device,dtype=joint.dtype)
  env.robot.write_root_state_to_sim(root,env_ids=index);env.robot.write_joint_state_to_sim(joint,torch.zeros_like(joint),env_ids=index)
  scale=np.maximum(.25,abs(q-nom)+.001);action=(q-nom)/scale;targets.append(action);scales.append(scale)
  for name in ('actions','raw_actions','previous_actions','previous_raw_actions'):getattr(env,name)[i]=torch.tensor(action,device=env.device)
  env._joint_targets[i]=torch.tensor(q,device=env.device);env._previous_joint_velocity[i]=0
  env._nominal_effort[i]=torch.tensor(np.clip(tau,-7.5,7.5) if bias else np.zeros(6),device=env.device,dtype=torch.float32)
 env._action_scale=torch.tensor(np.array(scales),device=env.device,dtype=torch.float32);env.robot.set_joint_position_target(env._joint_targets,joint_ids=env._joint_ids)
 env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.physics_dt)
 actions=torch.tensor(np.array(targets),device=env.device,dtype=torch.float32);rows=[[] for _ in entries];active=np.ones(4,dtype=bool)
 keys=['height_m','tilt_deg','height_fail','tilt_fail','knee_fail','probe_root_vz_m_s','probe_angular_speed_rad_s']
 keys += [f'foot/{i}/{k}' for i in (0,1) for k in ('contact','normal_force_z_n','slip_m_s','exact_sole_height_m')]
 keys += [f'joint/{n}/{f}' for n in names for f in ('position_rad','target_rad','torque_nm')]
 frames=[]
 if RECORD:
  import imageio.v2 as imageio
  from PIL import Image,ImageDraw
  from pxr import UsdGeom
  from isaaclab.sim.utils import get_current_stage
  origin=env.scene.env_origins[1].cpu().numpy();env.sim.set_camera_view(origin+np.array([.08,-1.1,.35]),origin+np.array([.08,0.,.35]))
  camera=UsdGeom.Camera(get_current_stage().GetPrimAtPath(cfg.viewer.cam_prim_path));camera.GetProjectionAttr().Set('orthographic');camera.GetHorizontalApertureAttr().Set(10.);camera.GetVerticalApertureAttr().Set(9.)
  env.render()
  for _ in range(6):env.sim.render()
 for step in range(120):
  _,reward,terminated,truncated,_=env.step(actions);done=terminated|truncated
  assert torch.isfinite(reward).all() and not env.robot.permanent_wrench_composer.active
  values=torch.stack([env._eval_snapshot[k].float() for k in keys],1).cpu().numpy()
  for i in range(4):
   if active[i]:rows[i].append(dict(zip(keys,values[i].tolist())))
  if RECORD and active[1] and not done[1]:
   env.sim.render();image=Image.fromarray(env.render(recompute=True));draw=ImageDraw.Draw(image);draw.rectangle((8,8,780,48),fill='white');draw.text((15,14),f'Endpoint-only test | Left support | t={(step+1)/60:.3f}s',fill='black');draw.text((15,30),'Motor gravity feedforward | 4x slow | Not a transfer/walking demonstration',fill='black');frames.append(np.asarray(image))
  active &= ~done.cpu().numpy().astype(bool)
  if not active.any():break
 for i,(side,bias) in enumerate(entries):
  run=best=0;peak=0.
  for j,x in enumerate(rows[i]):
   good=support_qualified(x,side,kin.mass*9.81);run=run+1 if good else 0;best=max(best,run)
   x.update(time_s=(j+1)/60,qualified_support=good)
   peak=max(peak,max(abs(x[f'joint/{n}/torque_nm']) for n in names));assert peak<=7.5001
  case={**static[i],'duration_s':len(rows[i])/60,'best_support_hold_s':best/60,'support_success':best>=12,'max_motor_torque_nm':peak,'samples':rows[i]}
  report['cases'].append(case);print('ENDPOINT SUPPORT',json.dumps({k:v for k,v in case.items() if k!='samples'}),flush=True)
 if RECORD and frames:
  imageio.mimwrite(str(OUT/'left_endpoint_support.mp4'),frames,fps=15,macro_block_size=2)
  print('SUPPORT VIDEO SAVED',OUT/'left_endpoint_support.mp4',flush=True)
 (OUT/('endpoint_recording_report.json' if RECORD else 'endpoint_report.json')).write_text(json.dumps(report,indent=2));env.close()
except Exception:traceback.print_exc();raise
finally:app.close()
