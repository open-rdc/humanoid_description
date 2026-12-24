"""Matched v17 actor-head output gains in the v19 handoff task, no learning."""
from pathlib import Path
import sys,json,runpy,traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/diagnostics/handoff_initialization';OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','handoff','--num_envs','1','--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/handoff_init_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='handoff_init_environment');app=ns['simulation_app']
import torch
from humanoid_handoff_task import initialize_handoff_actor
entries=[(factor,i) for factor in (1.,.5,.3) for i in range(16)];n=len(entries)
report={'scope':'Same noiseless source actor, original grounded states and v19 rewards; multiply inference output by factors equivalent to scaling the actor final affine layer at initialization. No motor/control limits changed; no learning result.','cases':[]}
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=n;cfg.sim.device='cuda:1';cfg.seed=42;cfg.episode_length_s=4;cfg.target_forward_velocity=.05;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01
 env=ns['Humanoid6DofEnv'](cfg=cfg);env.reset();wrapped=ns['RslRlVecEnvWrapper'](env);runner=ns['OnPolicyRunner'](wrapped,ns['create_runner_cfg'](),log_dir=None,device=env.device)
 source=ROOT/'logs/rsl_rl/humanoid_6dof_g1_walk_v17_transfer_plusx/2026-11-24_03-07-02_353800/model_1499.pt'
 initialize_handoff_actor(runner,source,ns['USD_PATH'],head_scale=1.);policy=runner.get_inference_policy(device=env.device)
 ids=torch.arange(n,device=env.device);indices=torch.tensor([i for _,i in entries],device=env.device)
 env._reset_idx(ids);env._landing_task.reset(ids,state_indices=indices);env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.physics_dt)
 factors=torch.tensor([f for f,_ in entries],device=env.device)[:,None]
 obs=wrapped.get_observations();active=np.ones(n,dtype=bool);samples=[[] for _ in entries];peak=0.
 keys=['height_m','tilt_deg','forward_distance_m','completed_steps','forward_completed_steps','height_fail','tilt_fail','knee_fail','handoff_event','supported_next_lift_event','clipped_action_fraction']
 for step in range(240):
  with torch.no_grad():actions=policy(obs)*factors
  obs,reward,done,_=wrapped.step(actions)
  assert torch.isfinite(obs['policy']).all() and torch.isfinite(reward).all() and not env.robot.permanent_wrench_composer.active
  peak=max(peak,float(env.robot.data.applied_torque[:,env._joint_ids].abs().max()));assert peak<=7.5001
  values=torch.stack([env._eval_snapshot[k].float() for k in keys],1).cpu().numpy()
  for i in range(n):
   if active[i]:samples[i].append(dict(zip(keys,values[i].tolist())))
  active &= ~done.cpu().numpy().astype(bool)
  if not active.any():break
 for i,(factor,state) in enumerate(entries):
  rows=samples[i];last=rows[-1]
  report['cases'].append({'factor':factor,'state_index':state,'duration_s':len(rows)/60.,'handoffs':last['completed_steps'],'supported_next_lift':bool(last['supported_next_lift_event']),'mean_clipped_action_fraction':float(np.mean([r['clipped_action_fraction'] for r in rows])),'forward_m':last['forward_distance_m'],'samples':rows})
 report['max_torque_nm']=peak;report['summary']=[]
 for f in (1.,.5,.3):
  sub=[c for c in report['cases'] if c['factor']==f]
  summary={'factor':f,'mean_duration_s':float(np.mean([c['duration_s'] for c in sub])),'handoffs':sum(c['handoffs'] for c in sub),'next_lifts':sum(c['supported_next_lift'] for c in sub),'mean_clipped_action_fraction':float(np.mean([c['mean_clipped_action_fraction'] for c in sub])),'mean_forward_m':float(np.mean([c['forward_m'] for c in sub]))}
  report['summary'].append(summary);print('INITIALIZATION COMPARISON',json.dumps(summary),flush=True)
 (OUT/'report.json').write_text(json.dumps(report,indent=2));env.close()
except Exception:traceback.print_exc();raise
finally:app.close()
