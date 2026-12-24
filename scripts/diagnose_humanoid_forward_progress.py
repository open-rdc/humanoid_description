"""Measure torso advance and support-foot slip per completed v14 step."""
from pathlib import Path
import sys,json,runpy,traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[1];VERSION=sys.argv[1] if len(sys.argv)>1 else 'v14'
if VERSION not in ('v14','v15'):raise ValueError('Choose v14 or v15')
PROFILE='advance' if VERSION=='v15' else 'grounded'
OUT=ROOT/'logs/diagnostics/forward_progress';OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile',PROFILE,'--num_envs','1','--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/forward_progress_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='forward_progress_environment');app=ns['simulation_app']
import torch
report={'scope':'Noise-free final v14 policy, each of 16 grounded starts once. Completed step and world-forward torso advance are measured independently.','episodes':[],'steps':[]}
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=16;cfg.sim.device='cuda:1';cfg.seed=42;cfg.episode_length_s=4;cfg.target_forward_velocity=.05 if VERSION=='v15' else .2;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01
 env=ns['Humanoid6DofEnv'](cfg=cfg);env.reset();task=env._landing_task;ids=torch.arange(16,device=env.device)
 wrapped=ns['RslRlVecEnvWrapper'](env);runner=ns['OnPolicyRunner'](wrapped,ns['create_runner_cfg'](),log_dir=None,device=env.device)
 checkpoint=ROOT/'logs/rsl_rl/humanoid_6dof_g1_walk_v14_grounded_plusx/2026-11-23_05-30-31_516176/model_1499.pt'
 if VERSION=='v15':checkpoint=ROOT/'logs/rsl_rl/humanoid_6dof_g1_walk_v15_advance_plusx/2026-11-23_06-48-47_797617/model_1499.pt'
 report['actor_version']=VERSION
 runner.load(str(checkpoint),load_optimizer=False,map_location=env.device);policy=runner.get_inference_policy(device=env.device)
 env._reset_idx(ids);task.reset(ids,state_indices=ids);env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.physics_dt);obs=wrapped.get_observations()
 active=np.ones(16,dtype=bool);origin=np.zeros(16);slip=np.zeros(16);air=np.zeros(16);samples=[[] for _ in range(16)]
 for step in range(240):
  with torch.no_grad():action=policy(obs)
  obs,reward,done,_=wrapped.step(action)
  keys=['forward_distance_m','forward_delta_m','tilt_deg','height_m','knee_fail','height_fail','tilt_fail','completed_step_event','completed_steps','landing_goal_side','qualified_goal_air']+[f'foot/{i}/{k}' for i in (0,1) for k in ('contact','slip_m_s','exact_sole_height_m')]
  values=torch.stack([env._eval_snapshot[k].float() for k in keys],1).cpu().numpy();ends=done.cpu().numpy().astype(bool)
  for i in range(16):
   if not active[i]:continue
   r=dict(zip(keys,values[i].tolist()));samples[i].append(r);goal=int(r['landing_goal_side']);support=1-goal
   slip[i]+=r[f'foot/{support}/slip_m_s']*r[f'foot/{support}/contact']/60;air[i]+=r['qualified_goal_air']/60
   if r['completed_step_event']:
    report['steps'].append({'state_index':i,'goal_side':goal,'time_s':(step+1)/60,'body_advance_m':r['forward_distance_m']-origin[i],'support_slip_m':slip[i],'supported_clear_air_s':air[i]})
    origin[i]=r['forward_distance_m'];slip[i]=0;air[i]=0
  active &= ~ends
  if not active.any():break
 for i,rows in enumerate(samples):
  last=rows[-1];report['episodes'].append({'state_index':i,'duration_s':len(rows)/60,'completed_steps':last['completed_steps'],'forward_m':last['forward_distance_m'],'failure_reasons':[k for k in ('height_fail','tilt_fail','knee_fail') if last[k]],'samples':rows})
 report['summary']={'episodes':16,'completed_steps':len(report['steps']),'steps_with_1cm_body_advance':sum(s['body_advance_m']>=.01 for s in report['steps']),'steps_with_1cm_advance_low_slip':sum(s['body_advance_m']>=.01 and s['support_slip_m']<=.015 and s['supported_clear_air_s']>=.05-1e-6 for s in report['steps']),'mean_episode_forward_m':float(np.mean([r['forward_m'] for r in report['episodes']]))}
 (OUT/(VERSION+'.json')).write_text(json.dumps(report,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v)));print('FORWARD BASELINE',json.dumps(report['summary'],default=lambda v:v.item() if isinstance(v,np.generic) else str(v)),flush=True);env.close()
except Exception:
 traceback.print_exc();raise
finally:app.close()
