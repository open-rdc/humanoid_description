"""Bounded two-stage target search from real landings; no learning or added support."""
from pathlib import Path
import sys,runpy,json,traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/diagnostics/landing_liftoff';OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','landing','--num_envs','1','--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/landing_liftoff_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='landing_liftoff_environment');app=ns['simulation_app']
import torch
from humanoid_step_reference import mirror_actions
rng=np.random.default_rng(23);candidates=[]
for k in range(32):
 # Canonical left goal: leave room to shift load, then shorten/advance that leg.
 shift=rng.uniform(-1,1,6);swing=shift.copy()
 shift[4:]=rng.uniform(-.6,.7,2)
 swing[2:4]=rng.uniform(-1,1,2);swing[4]=1.;swing[5]=rng.uniform(-1,.6)
 candidates.append((shift,swing))
entries=[(i,k) for i in (0,3,6,9) for k in range(len(candidates))];n=len(entries)
report={'scope':'128 bounded six-action probes from four representative real landing states. Two-stage load shift/lift with original free base, model, gains and 7.5 Nm motors. Existence of a short lift is not continuous walking.','cases':[]}
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=n;cfg.sim.device='cuda:1';cfg.seed=42;cfg.episode_length_s=2;cfg.target_forward_velocity=.2;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01
 env=ns['Humanoid6DofEnv'](cfg=cfg);env.reset();task=env._landing_task;ids=torch.arange(n,device=env.device);indices=torch.tensor([i for i,k in entries],device=env.device)
 env._reset_idx(ids);task.reset(ids,state_indices=indices);env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.physics_dt)
 stages=[]
 for stage in (0,1):
  stages.append(torch.tensor(np.array([candidates[k][stage] if task.bank['states'][i]['goal_swing_side']==0 else mirror_actions(candidates[k][stage]) for i,k in entries]),device=env.device,dtype=torch.float32))
 initial=env.raw_actions.clone();active=np.ones(n,dtype=bool);samples=[[] for _ in entries]
 max_torque=0.
 for step in range(48):
  if step<10:command=initial.lerp(stages[0],min(1.,(step+1)/6))
  else:command=stages[0].lerp(stages[1],min(1.,(step-9)/6))
  _,_,terminated,truncated,_=env.step(command)
  max_torque=max(max_torque,float(env.robot.data.applied_torque[:,env._joint_ids].abs().max()))
  assert max_torque<=7.5001
  keys=['height_m','tilt_deg','landing_success_event']+[f'foot/{side}/{key}' for side in (0,1) for key in ('contact','exact_sole_height_m','normal_force_z_n','air_time_s','forward_advance_m')]
  # Diagnostic schema names are shared by the walking evaluator.
  keys=[k for k in keys if k in env._eval_snapshot]
  values=torch.stack([env._eval_snapshot[k].float() for k in keys],1).detach().cpu().numpy()
  ends=(terminated|truncated).detach().cpu().numpy()
  for j,(state,k) in enumerate(entries):
   if not active[j]:continue
   row=dict(zip(keys,values[j].tolist()));row['step']=step+1;row['terminated']=bool(ends[j]);samples[j].append(row)
  active &= ~ends
 for j,(state,k) in enumerate(entries):
  goal=task.bank['states'][state]['goal_swing_side'];safe=[r for r in samples[j] if not r['terminated'] and r['height_m']>.26 and r['tilt_deg']<25 and r[f'foot/{1-goal}/contact'] and not r[f'foot/{goal}/contact']]
  peak=max((r[f'foot/{goal}/exact_sole_height_m'] for r in safe),default=0.)
  run=best=0
  for r in samples[j]:
   qualified=r in safe and r[f'foot/{goal}/exact_sole_height_m']>=.008
   run=run+1 if qualified else 0;best=max(best,run)
  report['cases'].append({'state_index':state,'candidate':k,'goal_side':goal,'max_safe_supported_clearance_m':peak,'best_safe_8mm_air_s':best*env.step_dt,'shift_action':stages[0][j].cpu().tolist(),'swing_action':stages[1][j].cpu().tolist(),'samples':samples[j]})
 report['max_torque_nm']=max_torque
 report['best_by_goal']=[max((c for c in report['cases'] if c['goal_side']==side),key=lambda c:(c['best_safe_8mm_air_s'],c['max_safe_supported_clearance_m'])) for side in (0,1)]
 report['short_lift_possible_both_sides']=all(c['best_safe_8mm_air_s']>=.05 for c in report['best_by_goal'])
 (OUT/'report.json').write_text(json.dumps(report,indent=2))
 for c in report['best_by_goal']:print('BEST',json.dumps({k:v for k,v in c.items() if k!='samples'}),flush=True)
 print('SHORT_LIFT_BOTH_SIDES',report['short_lift_possible_both_sides'],flush=True)
 env.close()
except Exception:
 traceback.print_exc();raise
finally:app.close()
