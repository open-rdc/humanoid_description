"""Measure COM, foot outlines and momentum together before automatic resets."""
from pathlib import Path
import sys,json,runpy,traceback,math
import numpy as np
ROOT=Path(__file__).resolve().parents[1];MODE=sys.argv[1] if len(sys.argv)>1 else 'baseline';COMPARE=MODE in ('pitch','coordinate','compact')
GAINS=(1.,1.2,1.4) if MODE=='coordinate' else (1.,.8,.6) if MODE=='compact' else (1.,.7,.5)
OUT=ROOT/(('logs/diagnostics/v19_compact_leg_comparison' if MODE=='compact' else 'logs/diagnostics/v19_coordinated_pitch_comparison' if MODE=='coordinate' else 'logs/diagnostics/v19_short_pitch_comparison') if COMPARE else 'logs/diagnostics/v19_com_landing');OUT.mkdir(parents=True,exist_ok=True)
entries=[(gain,i) for gain in (GAINS if COMPARE else (1.,)) for i in range(16)];N=len(entries)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','handoff','--num_envs','1','--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/com_landing_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='com_landing_environment');app=ns['simulation_app']
import torch
from isaaclab.utils.math import quat_apply
class MeasureEnv(ns['Humanoid6DofEnv']):
 def _get_dones(self):
  result=super()._get_dones();d=self.robot.data;heading=self._episode_heading
  lateral=torch.stack((-heading[:,1],heading[:,0],torch.zeros(self.num_envs,device=self.device)),1)
  com=(d.body_com_pos_w*self._body_mass_weights).sum(1)
  vel=(d.body_com_lin_vel_w*self._body_mass_weights).sum(1)
  local=self._g1_sole_support_vertices;n=local.shape[1]
  q=d.body_link_quat_w[:,self._feet_ids,None,:].expand(-1,-1,n,-1)
  corners=d.body_link_pos_w[:,self._feet_ids,None,:]+quat_apply(q.reshape(-1,4),local[None].expand(self.num_envs,-1,-1,-1).reshape(-1,3)).reshape(self.num_envs,2,n,3)
  x=((corners-self._episode_start_pos[:,None,None,:])*heading[:,None,None,:]).sum(3)
  y=((corners-self._episode_start_pos[:,None,None,:])*lateral[:,None,None,:]).sum(3)
  com_x=((com-self._episode_start_pos)*heading).sum(1);com_vx=(vel*heading).sum(1)
  capture=com_x+com_vx*torch.sqrt((com[:,2]-self.scene.env_origins[:,2]).clamp(.15,.55)/9.81)
  self._eval_snapshot.update(com_x_m=com_x,com_y_m=((com-self._episode_start_pos)*lateral).sum(1),com_z_m=com[:,2]-self.scene.env_origins[:,2],com_vx_m_s=com_vx,com_vy_m_s=(vel*lateral).sum(1),diagnostic_capture_x_m=capture,
   root_vz_m_s=d.root_lin_vel_w[:,2].clone(),pitch_gravity_x=d.projected_gravity_b[:,0].clone())
  for i in (0,1):
   self._eval_snapshot.update({f'foot/{i}/back_x_m':x[:,i].amin(1),f'foot/{i}/front_x_m':x[:,i].amax(1),f'foot/{i}/min_y_m':y[:,i].amin(1),f'foot/{i}/max_y_m':y[:,i].amax(1)})
  return result
report={'control_comparison_mode':MODE,'scope':'16 original grounded starts, deterministic final v19 actor, no model/control changes. Foot intervals are projected sole collision outlines, not measured center of pressure. Capture position is a simplified sagittal momentum indicator, not a complete stability criterion.','episodes':[]}
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=N;cfg.sim.device='cuda:1';cfg.seed=42;cfg.episode_length_s=4.;cfg.target_forward_velocity=.05;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01
 env=MeasureEnv(cfg=cfg);env.reset();ids=torch.arange(N,device=env.device)
 wrapped=ns['RslRlVecEnvWrapper'](env);runner=ns['OnPolicyRunner'](wrapped,ns['create_runner_cfg'](),log_dir=None,device=env.device)
 source=ROOT/'logs/rsl_rl/humanoid_6dof_g1_walk_v19_handoff_plusx/2026-11-24_14-02-10_512984/model_1499.pt'
 runner.load(str(source),load_optimizer=False,map_location=env.device);policy=runner.get_inference_policy(device=env.device)
 env._reset_idx(ids);env._landing_task.reset(ids,state_indices=torch.tensor([i for _,i in entries],device=env.device));env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.physics_dt)
 env._action_scale=torch.tensor([[.25,.25,.25*gain,.25*gain,.25*gain if MODE=='compact' else .25,.25*gain if MODE=='compact' else .25] for gain,_ in entries],device=env.device)
 initial_goal=env._landing_task.goal.cpu().tolist();obs=wrapped.get_observations();active=np.ones(N,dtype=bool);rows=[[] for _ in range(N)]
 keys=['episode_step','height_m','tilt_deg','height_fail','tilt_fail','knee_fail','forward_distance_m','root_vz_m_s','com_x_m','com_y_m','com_z_m','com_vx_m_s','com_vy_m_s','diagnostic_capture_x_m','handoff_event','handoff_complete','supported_next_lift_event','clipped_action_fraction']
 keys += [f'foot/{i}/{k}' for i in (0,1) for k in ('back_x_m','front_x_m','min_y_m','max_y_m','contact','touchdown','touchdown_air_time_s','normal_force_z_n','slip_m_s','exact_sole_height_m')]
 keys += [f'joint/{k}/{field}' for k in ns['CONTROLLED_JOINTS'] for field in ('position_rad','target_rad','torque_nm')]
 for _ in range(240):
  with torch.no_grad():action=policy(obs)
  obs,reward,done,_=wrapped.step(action)
  assert torch.isfinite(obs['policy']).all() and torch.isfinite(reward).all()
  assert not env.robot.permanent_wrench_composer.active
  values=torch.stack([env._eval_snapshot[k].float() for k in keys],1).cpu().numpy()
  for i in range(N):
   if active[i]:rows[i].append(dict(zip(keys,values[i].tolist())))
  active &= ~done.cpu().numpy().astype(bool)
  if not active.any():break
 for i,samples in enumerate(rows):
  side=initial_goal[i]
  touchdown=next((j for j,x in enumerate(samples) if x[f'foot/{side}/touchdown'] and x[f'foot/{side}/touchdown_air_time_s']>=.05-1e-6),None)
  item={'pitch_gain':entries[i][0],'state_index':entries[i][1],'initial_goal_side':side,'duration_s':len(samples)/60,'first_touchdown_index':touchdown,'samples':samples}
  if touchdown is not None:
   x=samples[touchdown];heel=x[f'foot/{side}/back_x_m'];front=x[f'foot/{side}/front_x_m']
   item['at_touchdown']={'time_s':(touchdown+1)/60,'com_minus_receiving_heel_m':x['com_x_m']-heel,'capture_minus_receiving_heel_m':x['diagnostic_capture_x_m']-heel,'com_minus_receiving_center_m':x['com_x_m']-(heel+front)/2,'com_vx_m_s':x['com_vx_m_s'],'com_vy_m_s':x['com_vy_m_s'],'height_m':x['height_m'],'root_vz_m_s':x['root_vz_m_s'],'other_foot_contact':bool(x[f'foot/{1-side}/contact']),'max_swing_clearance_m':max(z[f'foot/{side}/exact_sole_height_m'] for z in samples[:touchdown+1]),'foot_center_advance_m':(heel+front-samples[0][f'foot/{side}/back_x_m']-samples[0][f'foot/{side}/front_x_m'])/2}
  report['episodes'].append(item)
 events=[x['at_touchdown'] for x in report['episodes'] if 'at_touchdown' in x]
 report['summary']={'episodes':N,'touchdowns':len(events),'com_behind_receiving_heel_count':sum(x['com_minus_receiving_heel_m']<0 for x in events),'capture_behind_receiving_heel_count':sum(x['capture_minus_receiving_heel_m']<0 for x in events),'mean_duration_s':float(np.mean([e['duration_s'] for e in report['episodes']]))}
 if events:
  report['summary'].update({k:float(np.mean([x[k] for x in events])) for k in ('com_minus_receiving_heel_m','capture_minus_receiving_heel_m','com_vx_m_s','com_vy_m_s','height_m','root_vz_m_s','foot_center_advance_m')})
 if COMPARE:
  report['comparison']=[]
  for gain in GAINS:
   cases=[x for x in report['episodes'] if x['pitch_gain']==gain];events=[x['at_touchdown'] for x in cases if 'at_touchdown' in x]
   result={'pitch_gain':gain,'touchdowns':len(events),'mean_duration_s':float(np.mean([x['duration_s'] for x in cases]))}
   for key in ('com_minus_receiving_heel_m','capture_minus_receiving_heel_m','com_vx_m_s','foot_center_advance_m','max_swing_clearance_m'):
    result[key]=float(np.mean([x[key] for x in events])) if events else None
   report['comparison'].append(result);print('PITCH COMPARISON',json.dumps(result),flush=True)
 (OUT/'report.json').write_text(json.dumps(report,indent=2));print('COM LANDING DIAGNOSIS',json.dumps(report['summary']),flush=True);env.close()
except Exception:traceback.print_exc();raise
finally:app.close()
