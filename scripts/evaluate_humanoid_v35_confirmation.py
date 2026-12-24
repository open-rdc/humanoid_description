"""Evaluate the saved v31 actor for120s on4 representative starts x4 conditions; no learning."""
from pathlib import Path
import sys,json,runpy,traceback,csv,os
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'records/confirmation_v35_20261220/new24';OUT.mkdir(parents=True,exist_ok=True)
PROTOCOL=json.loads((OUT.parent/'protocol.json').read_text())
N=len(PROTOCOL['cases'])
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','sustain','--straight_walk','--track_line','--recenter_walk','--pace_walk','--line_refine_walk','--speed_refine','--num_envs','1','--headless','--device','cuda:0','--play','--play_steps','1','--eval_report','/tmp/v35_confirmation_unused.json','--landing_states_file',PROTOCOL['landing_states_file'],'--stance_file',str(ROOT/'experiments/g1_walk_v24_sustain_plusx/stance.json'),'--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='long_evaluation');app=ns['simulation_app']
import torch
import humanoid_speed_refine_task as recenter_module
from humanoid_line_walk_task import LineWalkTask
class PrescribedPaceTask(recenter_module.SpeedRefineWalkTask):
 def __init__(self,env,path,usd_path):
  # Retain the trained v31 reward/observations, bypass automatic v28 training
  # variation. The exact same manual scenarios as v27/v28 are applied below.
  LineWalkTask.__init__(self,env,path,usd_path)
recenter_module.SpeedRefineWalkTask=PrescribedPaceTask
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=N;cfg.sim.device='cuda:0';cfg.seed=42;cfg.episode_length_s=120.;cfg.target_forward_velocity=0.;cfg.action_scale=(.6,.6,.25,.25,.25,.25);cfg.march_clearance_m=.01
 class MeasuredEnv(ns['Humanoid6DofEnv']):
  def _get_dones(self):
   result=super()._get_dones()
   displacement=self.robot.data.root_pos_w-self._episode_start_pos
   h=self._episode_heading;lateral=torch.stack((-h[:,1],h[:,0],torch.zeros_like(h[:,0])),1)
   self._eval_snapshot['lateral_distance_m']=(displacement*lateral).sum(1)
   q=self.robot.data.root_quat_w;w,x,y,z=q.unbind(-1)
   yaw=torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z));start=torch.atan2(h[:,1],h[:,0]);delta=yaw-start
   self._eval_snapshot['heading_error_deg']=torch.rad2deg(torch.atan2(torch.sin(delta),torch.cos(delta)))
   # Store actual root-link orientation, not inferred signed angles from total tilt.
   pitch=torch.asin((2*(w*y-z*x)).clamp(-1,1))
   roll=torch.atan2(2*(w*x+y*z),1-2*(x*x+y*y))
   self._eval_snapshot.update(root_roll_deg=torch.rad2deg(roll),root_pitch_deg=torch.rad2deg(pitch),root_yaw_deg=torch.rad2deg(yaw),root_quat_w=w.clone(),root_quat_x=x.clone(),root_quat_y=y.clone(),root_quat_z=z.clone())
   return result
 env=MeasuredEnv(cfg=cfg);env.reset();assert isinstance(env._landing_task,PrescribedPaceTask) and not hasattr(env._landing_task,'perturbed')
 assert not env.robot.is_fixed_base
 wrapped=ns['RslRlVecEnvWrapper'](env);runner=ns['OnPolicyRunner'](wrapped,ns['create_runner_cfg'](),log_dir=None,device=env.device)
 from humanoid_loadshift_task import configure_loadshift_policy
 configure_loadshift_policy(runner)
 source=ROOT/PROTOCOL['checkpoint']
 assert __import__('hashlib').sha256(source.read_bytes()).hexdigest()==PROTOCOL['checkpoint_sha256']
 runner.load(str(source),load_optimizer=False,map_location=env.device);policy=runner.get_inference_policy(device=env.device)
 ids=torch.arange(N,device=env.device);starts=torch.tensor([c['state_index'] for c in PROTOCOL['cases']],device=env.device)
 from humanoid_robust_walk_task import apply_material_factors,perturb_grounded_reset
 factors=torch.tensor([c['robot_friction_factor'] for c in PROTOCOL['cases']],device=env.device)
 material_readback=apply_material_factors(env.robot,factors)
 env._reset_idx(ids);env._landing_task.reset(ids,state_indices=starts)
 yaw=torch.tensor([c['yaw_delta_deg'] for c in PROTOCOL['cases']],device=env.device)
 changed=ids[yaw!=0]
 perturb_grounded_reset(env,env._landing_task,changed,yaw[changed],torch.zeros(len(changed),2,device=env.device),torch.zeros(len(changed),6,device=env.device))
 env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.physics_dt)
 obs=wrapped.get_observations();active=np.ones(N,dtype=bool);rows=[[] for _ in range(N)]
 for step in range(env.max_episode_length+2):
  with torch.no_grad(): action=policy(obs)
  obs,reward,done,_=wrapped.step(action)
  assert torch.isfinite(obs['policy']).all() and torch.isfinite(reward).all()
  assert not env.robot.permanent_wrench_composer.active
  snap=env._eval_snapshot;keys=[k for k,v in snap.items() if v.ndim==1]
  values=torch.stack([snap[k].float() for k in keys],1).cpu().numpy()
  for i in np.flatnonzero(active):rows[i].append({'time_s':(step+1)*env.step_dt,**dict(zip(keys,values[i].tolist()))})
  active &= ~done.cpu().numpy().astype(bool)
  if step%60==0:
   (OUT/'progress.json').write_text(json.dumps({'time_s':(step+1)*env.step_dt,'active':int(active.sum())}))
  if step%300==0:print('EVAL',round((step+1)*env.step_dt,2),'s; active',int(active.sum()),flush=True)
  if not active.any():break
 cases=[]
 for i,samples in enumerate(rows):
  last=samples[-1];causes=[k for k in ('height_fail','tilt_fail','knee_fail','drift_fail') if last.get(k,0)]
  cases.append({'case_id':i,'state_index':int(starts[i]),'condition':PROTOCOL['cases'][i]['condition'],'yaw_delta_deg':PROTOCOL['cases'][i]['yaw_delta_deg'],'friction_factor':float(factors[i]),'duration_s':last['time_s'],'loaded_steps':int(last['continue_count']),'forward_m':last['forward_distance_m'],'max_tilt_deg':max(r['tilt_deg'] for r in samples),'min_height_m':min(r['height_m'] for r in samples),'reached_120s':bool(last.get('timeout',0)) and not causes,'failure_reasons':causes,'forward_at_6s_m':next((r['forward_distance_m'] for r in samples if r['time_s']>=6),None),'steps_at_6s':next((r['continue_count'] for r in samples if r['time_s']>=6),None)})
 report={'checkpoint':str(source.relative_to(ROOT)),'horizon_s':120,'seed':42,'external_support':False,'training_updates_applied':0,'material_readback':material_readback,'scope':PROTOCOL['scope'],'cases':cases}
 report['summary']={'reached_120s':sum(c['reached_120s'] for c in cases),'reached_6s':sum(c['duration_s']>=6 for c in cases),'median_duration_s':float(np.median([c['duration_s'] for c in cases])),'max_duration_s':max(c['duration_s'] for c in cases),'max_loaded_steps':max(c['loaded_steps'] for c in cases),'max_forward_m':max(c['forward_m'] for c in cases)}
 (OUT/'report.json').write_text(json.dumps(report,indent=2))
 with (OUT/'trajectories.csv').open('w') as f:
  keys=['case_id','state_index']+list(rows[0][0]);w=csv.DictWriter(f,keys);w.writeheader()
  for i,samples in enumerate(rows):
   for r in samples:w.writerow({'case_id':i,'state_index':int(starts[i]),**r})
 print('LONG EVALUATION COMPLETE',json.dumps(report),flush=True);env.close()
except Exception:traceback.print_exc();raise
finally:app.close()
