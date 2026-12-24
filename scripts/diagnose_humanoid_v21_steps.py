"""Measure incidental steps in the load-transfer policy, independent of its goal."""
from pathlib import Path
import sys,json,runpy,traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/diagnostics/v21_steps';OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','loadshift','--num_envs','1','--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/v21_steps_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='v21_steps_environment');app=ns['simulation_app']
import torch
from isaaclab.utils.math import quat_apply
from humanoid_loadshift_task import configure_loadshift_policy
class MeasureEnv(ns['Humanoid6DofEnv']):
 def _get_dones(self):
  result=super()._get_dones();d=self.robot.data;heading=self._episode_heading
  local=self._landing_task.local_centers[None].expand(self.num_envs,-1,-1)
  centers=d.body_link_pos_w[:,self._feet_ids]+quat_apply(d.body_link_quat_w[:,self._feet_ids].reshape(-1,4),local.reshape(-1,3)).reshape(self.num_envs,2,3)
  x=((centers-self._episode_start_pos[:,None])*heading[:,None]).sum(2)
  com=(d.body_com_pos_w*self._body_mass_weights).sum(1)
  self._eval_snapshot.update(step_body_x_m=((d.root_pos_w-self._episode_start_pos)*heading).sum(1),step_com_x_m=((com-self._episode_start_pos)*heading).sum(1))
  for side in (0,1):self._eval_snapshot[f'step_foot_{side}_x_m']=x[:,side].clone()
  return result
report={'scope':'Final v21 loadshift actor, deterministic, all 16 original grounded starts. Incidental stepping is evaluated independently of the requested load-transfer goal. A positive body displacement alone may be sliding. No model/control changes.','episodes':[]}
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=16;cfg.sim.device='cuda:1';cfg.seed=42;cfg.episode_length_s=4.;cfg.target_forward_velocity=0.;cfg.action_scale=(.6,.6,.25,.25,.25,.25);cfg.march_clearance_m=.01
 env=MeasureEnv(cfg=cfg);env.reset();ids=torch.arange(16,device=env.device)
 wrapped=ns['RslRlVecEnvWrapper'](env);runner=ns['OnPolicyRunner'](wrapped,ns['create_runner_cfg'](),log_dir=None,device=env.device);configure_loadshift_policy(runner)
 checkpoint=ROOT/'logs/rsl_rl/humanoid_6dof_g1_walk_v21_loadshift_plusx/2026-11-25_06-40-41_039382/model_1499.pt'
 runner.load(str(checkpoint),load_optimizer=False,map_location=env.device);policy=runner.get_inference_policy(device=env.device)
 env._reset_idx(ids);env._landing_task.reset(ids,state_indices=ids);env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.physics_dt)
 obs=wrapped.get_observations();active=np.ones(16,dtype=bool);rows=[[] for _ in range(16)]
 keys=['episode_step','height_m','tilt_deg','height_fail','tilt_fail','knee_fail','step_body_x_m','step_com_x_m','step_foot_0_x_m','step_foot_1_x_m','loadshift_support_share','loadshift_success_event']
 keys += [f'foot/{i}/{k}' for i in (0,1) for k in ('contact','normal_force_z_n','slip_m_s','exact_sole_height_m')]
 for _ in range(240):
  with torch.no_grad():action=policy(obs)
  obs,_,done,_=wrapped.step(action)
  assert torch.isfinite(obs['policy']).all() and not env.robot.permanent_wrench_composer.active
  values=torch.stack([env._eval_snapshot[k].float() for k in keys],1).cpu().numpy()
  for i in range(16):
   if active[i]:rows[i].append(dict(zip(keys,values[i].tolist())))
  active &= ~done.cpu().numpy().astype(bool)
  if not active.any():break
 weight=env._landing_task.total_weight
 for i,samples in enumerate(rows):
  events=[];previous=[True,True];air=[0.,0.];peak=[0.,0.];supported=[0.,0.];slip=[0.,0.];origin=[0.,0.];body_origin=[0.,0.];in_air=[False,False]
  for frame,x in enumerate(samples):
   for side in (0,1):
    own=bool(x[f'foot/{side}/contact']);other=1-side;safe=x['height_m']>.26 and x['tilt_deg']<25 and not any(x[k] for k in ('height_fail','tilt_fail','knee_fail'))
    if not own and previous[side]:
     in_air[side]=True;air[side]=peak[side]=supported[side]=slip[side]=0.;origin[side]=x[f'step_foot_{side}_x_m'];body_origin[side]=x['step_body_x_m']
    if not own and in_air[side]:
     air[side]+=1/60;peak[side]=max(peak[side],x[f'foot/{side}/exact_sole_height_m'])
     support=bool(x[f'foot/{other}/contact']) and x[f'foot/{other}/normal_force_z_n']>=.4*weight and safe
     if support and x[f'foot/{side}/exact_sole_height_m']>=.008:supported[side]+=1/60
     if x[f'foot/{other}/contact']:slip[side]+=x[f'foot/{other}/slip_m_s']/60
    if own and not previous[side] and in_air[side]:
     advance=x[f'step_foot_{side}_x_m']-origin[side];body=x['step_body_x_m']-body_origin[side];lead=x[f'step_foot_{side}_x_m']-x[f'step_foot_{other}_x_m']
     qualified=bool(safe and air[side]>=.05-1e-6 and peak[side]>=.008 and supported[side]>=.05-1e-6 and slip[side]<=.015 and advance>=.01 and body>=.005 and lead>=.005 and x[f'foot/{other}/contact'] and x[f'foot/{other}/slip_m_s']<=.06)
     events.append({'time_s':(frame+1)/60,'side':side,'air_s':air[side],'peak_clearance_m':peak[side],'supported_clear_air_s':supported[side],'stance_slip_during_air_m':slip[side],'foot_forward_advance_m':advance,'body_forward_advance_m':body,'foot_lead_m':lead,'qualified_forward_step':qualified})
     in_air[side]=False
    previous[side]=own
  safe_rows=[x for x in samples if x['height_m']>.26 and x['tilt_deg']<25]
  good=[x for x in events if x['qualified_forward_step']];alternating=sum(a['side']!=b['side'] for a,b in zip(good,good[1:]))
  r={'state_index':i,'requested_support_side':int(env._landing_task.bank['states'][i]['goal_swing_side']),'duration_s':len(samples)/60,'max_safe_body_forward_m':max((x['step_body_x_m'] for x in safe_rows),default=0),'qualified_forward_steps':len(good),'qualified_alternating_transitions':alternating,'touchdowns':events,'samples':samples}
  report['episodes'].append(r)
 ranking=sorted(report['episodes'],key=lambda e:(e['qualified_forward_steps'],e['qualified_alternating_transitions'],e['max_safe_body_forward_m']),reverse=True)
 report['ranking']=[{k:e[k] for k in ('state_index','duration_s','max_safe_body_forward_m','qualified_forward_steps','qualified_alternating_transitions')} for e in ranking]
 report['summary']={'episodes':16,'episodes_with_forward_step':sum(e['qualified_forward_steps']>0 for e in ranking),'total_qualified_forward_steps':sum(e['qualified_forward_steps'] for e in ranking),'best_state':ranking[0]['state_index']}
 (OUT/'report.json').write_text(json.dumps(report,indent=2));print('V21 STEP DIAGNOSIS',json.dumps(report['summary']),flush=True)
 for e in report['ranking'][:4]:print('TOP STEP CASE',json.dumps(e),flush=True)
 env.close()
except Exception:traceback.print_exc();raise
finally:app.close()
