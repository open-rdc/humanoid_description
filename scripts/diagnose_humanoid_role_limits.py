"""Matched v20 tests of stance/swing target ranges, not mechanical limits."""
from pathlib import Path
import sys,json,runpy,traceback,math
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/diagnostics/v20_role_limits';OUT.mkdir(parents=True,exist_ok=True)
CASES=[('baseline',None,None),('stance_knee20','stance_knee',20),('stance_knee15','stance_knee',15),('stance_pitch8','stance_pitch',8),('swing_pitch8','swing_pitch',8),('stance_roll8','stance_roll',8),('swing_roll8','swing_roll',8),('swing_knee20','swing_knee',20)]
entries=[(case,i) for case in CASES for i in range(16)];N=len(entries)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','compact','--num_envs','1','--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/role_limits_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='role_limit_environment');app=ns['simulation_app']
import torch
from isaaclab.utils.math import quat_apply
from humanoid_role_limits import limit_role_targets
from humanoid_compact_handoff_task import configure_compact_policy
class RoleEnv(ns['Humanoid6DofEnv']):
 def _pre_physics_step(self,actions):
  previous=self._joint_targets.clone();super()._pre_physics_step(actions)
  if hasattr(self,'role_loads'):
   loads=torch.stack([s.data.force_matrix_w[:,0,0,2].clamp(min=0) for s in self._foot_sensors],1)*self._foot_contact
   self.role_loads.lerp_(loads,.25)
   bounded,_=limit_role_targets(self._joint_targets,previous,self._default_controlled_joint_pos,self.role_loads,self.role_weight,self.role_stance_delta,self.role_swing_delta,self.role_stance_cap,self.role_swing_cap,self.step_dt,self.cfg.max_target_speed)
   self._joint_targets.copy_(bounded)
 def _get_dones(self):
  result=super()._get_dones();d=self.robot.data;heading=self._episode_heading
  com=(d.body_com_pos_w*self._body_mass_weights).sum(1);v=(d.body_com_lin_vel_w*self._body_mass_weights).sum(1)
  p=self._g1_sole_support_vertices;n=p.shape[1];q=d.body_link_quat_w[:,self._feet_ids,None].expand(-1,-1,n,-1)
  corners=d.body_link_pos_w[:,self._feet_ids,None]+quat_apply(q.reshape(-1,4),p[None].expand(self.num_envs,-1,-1,-1).reshape(-1,3)).reshape(self.num_envs,2,n,3)
  heel=(corners*heading[:,None,None]).sum(3).amin(2)
  com_x=(com*heading).sum(1)
  self._eval_snapshot.update(role_com_vx_m_s=(v*heading).sum(1),role_heel_margin_left_m=com_x-heel[:,0],role_heel_margin_right_m=com_x-heel[:,1])
  return result
report={'scope':'Deterministic final v20 actor, same 16 original grounded starts per case. Only position-target bounds change with measured load; mechanical limits/model/actuator/gains/filter/slew/reward unchanged. No external support, no training. Ranges observed before failure are not proven walking requirements.','cases':[]}
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=N;cfg.sim.device='cuda:1';cfg.seed=42;cfg.episode_length_s=4.;cfg.target_forward_velocity=.05;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01
 env=RoleEnv(cfg=cfg);env.reset();wrapped=ns['RslRlVecEnvWrapper'](env);runner=ns['OnPolicyRunner'](wrapped,ns['create_runner_cfg'](),log_dir=None,device=env.device);configure_compact_policy(runner)
 source=ROOT/'logs/rsl_rl/humanoid_6dof_g1_walk_v20_compact_plusx/2026-11-24_15-39-32_671781/model_1499.pt'
 runner.load(str(source),load_optimizer=False,map_location=env.device);policy=runner.get_inference_policy(device=env.device)
 ids=torch.arange(N,device=env.device);indices=torch.tensor([i for _,i in entries],device=env.device)
 env._reset_idx(ids);env._landing_task.reset(ids,state_indices=indices);env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.physics_dt)
 env.role_weight=float(env.robot.root_physx_view.get_masses()[0].sum())*9.81
 env.role_loads=torch.tensor([s['normal_forces_n'] for s in env._landing_task.bank['states']],device=env.device)[indices].clone()
 stance=np.full((N,6),10.);swing=stance.copy();stance_caps=np.full(N,10.);swing_caps=stance_caps.copy()
 for i,((label,kind,degrees),state) in enumerate(entries):
  if kind=='stance_knee':stance_caps[i]=math.radians(degrees)
  if kind=='swing_knee':swing_caps[i]=math.radians(degrees)
  if kind=='stance_pitch':stance[i,2:4]=math.radians(degrees)
  if kind=='swing_pitch':swing[i,2:4]=math.radians(degrees)
  if kind=='stance_roll':stance[i,:2]=math.radians(degrees)
  if kind=='swing_roll':swing[i,:2]=math.radians(degrees)
 env.role_stance_delta=torch.tensor(stance,device=env.device,dtype=torch.float32);env.role_swing_delta=torch.tensor(swing,device=env.device,dtype=torch.float32)
 env.role_stance_cap=torch.tensor(stance_caps,device=env.device,dtype=torch.float32);env.role_swing_cap=torch.tensor(swing_caps,device=env.device,dtype=torch.float32)
 obs=wrapped.get_observations();active=np.ones(N,dtype=bool);samples=[[] for _ in entries];peak_torque=0.
 keys=['height_m','tilt_deg','forward_distance_m','height_fail','tilt_fail','knee_fail','role_com_vx_m_s','role_heel_margin_left_m','role_heel_margin_right_m','handoff_event','supported_next_lift_event']
 keys += [f'foot/{i}/{k}' for i in (0,1) for k in ('contact','touchdown','touchdown_air_time_s','normal_force_z_n','slip_m_s','exact_sole_height_m')]
 keys += [f'joint/{name}/{field}' for name in ns['CONTROLLED_JOINTS'] for field in ('position_rad','target_rad','torque_nm')]
 for _ in range(240):
  previous=env._joint_targets.clone()
  with torch.no_grad():action=policy(obs)
  obs,reward,done,_=wrapped.step(action)
  assert torch.isfinite(obs['policy']).all() and torch.isfinite(reward).all() and not env.robot.permanent_wrench_composer.active
  live=torch.tensor(active,device=env.device)&~done.bool()
  assert ((env._joint_targets[live]-previous[live]).abs()<=cfg.max_target_speed*env.step_dt+1e-5).all()
  values=torch.stack([env._eval_snapshot[k].float() for k in keys],1).cpu().numpy()
  for i in range(N):
   if active[i]:samples[i].append(dict(zip(keys,values[i].tolist())))
  active &= ~done.cpu().numpy().astype(bool)
  if not active.any():break
 for i,(case,state) in enumerate(entries):
  rows=samples[i];last=rows[-1];side=env._landing_task.bank['states'][state]['goal_swing_side'];touch=next((x for x in rows if x[f'foot/{side}/touchdown'] and x[f'foot/{side}/touchdown_air_time_s']>=.05-1e-6),None)
  peak=max(abs(x[f'joint/{name}/torque_nm']) for x in rows for name in ns['CONTROLLED_JOINTS']);peak_torque=max(peak_torque,peak);assert peak<=7.5001
  supported_air=sum(not x[f'foot/{side}/contact'] and x[f'foot/{1-side}/normal_force_z_n']>=.4*env.role_weight and x['height_m']>.26 and x['tilt_deg']<25 and x[f'foot/{side}/exact_sole_height_m']>=.008 for x in rows)/60
  item={'label':case[0],'state_index':state,'duration_s':len(rows)/60,'supported_clear_air_s':supported_air,'max_swing_clearance_m':max(x[f'foot/{side}/exact_sole_height_m'] for x in rows),'touchdown_after_50ms_air':touch is not None,'forward_m':last['forward_distance_m'],'handoffs':sum(x['handoff_event'] for x in rows),'next_lifts':sum(x['supported_next_lift_event'] for x in rows),'samples':rows}
  if touch:item['touchdown_com_heel_margin_m']=touch[['role_heel_margin_left_m','role_heel_margin_right_m'][side]]
  report['cases'].append(item)
 report['summary']=[]
 for label,_,_ in CASES:
  cases=[c for c in report['cases'] if c['label']==label];touches=[c['touchdown_com_heel_margin_m'] for c in cases if 'touchdown_com_heel_margin_m' in c]
  s={'label':label,'mean_duration_s':float(np.mean([c['duration_s'] for c in cases])),'mean_supported_clear_air_s':float(np.mean([c['supported_clear_air_s'] for c in cases])),'mean_forward_m':float(np.mean([c['forward_m'] for c in cases])),'touchdowns':sum(c['touchdown_after_50ms_air'] for c in cases),'mean_touchdown_com_heel_margin_m':float(np.mean(touches)) if touches else None,'handoffs':sum(c['handoffs'] for c in cases),'next_lifts':sum(c['next_lifts'] for c in cases)}
  report['summary'].append(s);print('ROLE LIMIT COMPARISON',json.dumps(s),flush=True)
 report['max_torque_nm']=peak_torque;report['observed_ranges_deg']={}
 for role in ('stance','supported_swing'):
  report['observed_ranges_deg'][role]={}
  for joint,name in enumerate(ns['CONTROLLED_JOINTS']):
   side=joint%2;vals=[]
   for c in report['cases']:
    if c['label']!='baseline':continue
    for x in c['samples']:
     if x['height_fail'] or x['tilt_fail'] or x['knee_fail']:continue
     contact=x[f'foot/{side}/contact'];load=x[f'foot/{side}/normal_force_z_n']
     qualifies=contact and load>=.4*env.role_weight if role=='stance' else not contact and x[f'foot/{1-side}/normal_force_z_n']>=.4*env.role_weight
     if qualifies:vals.append(math.degrees(x[f'joint/{name}/position_rad']))
   report['observed_ranges_deg'][role][name]={'sample_count':len(vals),'p10':float(np.percentile(vals,10)) if vals else None,'p90':float(np.percentile(vals,90)) if vals else None,'min':min(vals) if vals else None,'max':max(vals) if vals else None}
 (OUT/'report.json').write_text(json.dumps(report,indent=2));print('ROLE LIMIT CHECKS PASSED torque',peak_torque,flush=True);env.close()
except Exception:traceback.print_exc();raise
finally:app.close()
