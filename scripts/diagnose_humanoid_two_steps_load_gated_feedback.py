"""Join alternating coordinated references without resetting between steps; diagnostic only."""
from pathlib import Path
import sys,runpy,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/diagnostics/two_steps_load_gated_feedback';OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','exchange','--checkpoint',str(sorted((ROOT/'logs/rsl_rl/humanoid_6dof_g1_walk_v8_exchange_plusx').glob('*/model_1499.pt'))[-1]),'--num_envs','1','--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/two_steps_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='two_step_environment');app=ns['simulation_app']
import torch
from humanoid_step_reference import mirror_actions,reference_action,mirror_observations,mirror_action_tensor
reference_data=json.loads((ROOT/'logs/diagnostics/coordinated_step/reference_actions.json').read_text());base=np.asarray(reference_data['actions'])
report={'model':ns['USD_PATH'],'checkpoint':str(ns['args_cli'].checkpoint),'scope':'Second step uses the existing actor with reflected current observations/actions for the right swing. No additional learning. Only reset before each two-step trial, never between the two steps. Same nominal start/model/motors/PD/filters/action range/7.5Nm cap. No external support or added gravity compensation. Start second only after first qualified landing and requested safe double-support dwell. Diagnostic action references, not a learned continuous walking policy.', 'cases':[]}
def save():(OUT/'report.json').write_text(json.dumps(report,indent=2))
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=1;cfg.sim.device='cuda:1';cfg.seed=42;cfg.target_forward_velocity=.2;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01
 cfg.gait_stance_fraction=.55
 env=ns['Humanoid6DofEnv'](cfg=cfg)
 total_weight=float(env.robot.root_physx_view.get_masses()[0].sum().item())*9.81
 wrapped=ns['RslRlVecEnvWrapper'](env,clip_actions=1.)
 runner=ns['OnPolicyRunner'](wrapped,ns['create_runner_cfg'](),log_dir=None,device=env.device)
 checkpoint=Path(ns['args_cli'].checkpoint);ns['validate_checkpoint'](checkpoint,wrapped)
 runner.load(str(checkpoint),load_optimizer=False,map_location=env.device);policy=runner.get_inference_policy(device=env.device)
 source=json.loads((ROOT/'logs/diagnostics/swing_comparison/v8_with_root.json').read_text())['samples']
 initial_phase=(source[0]['gait_phase']-env.step_dt/.8)%1
 def state_action(side):
    obs=wrapped.get_observations()
    if side==1:
        obs=obs.clone();obs['policy']=mirror_observations(obs['policy'])
    with torch.no_grad():a=policy(obs)
    if side==1:a=mirror_action_tensor(a)
    return a[0].clamp(-1,1).detach().cpu().numpy()

 for first_side in (0,1):
  first=base if first_side==0 else mirror_actions(base);second=mirror_actions(first)
  for threshold in (.6,.7):
   dwell=.05
   for bridge in (.05,):
    env._nominal_effort.zero_();env.reset();env._gait_phase[:]=(initial_phase+.5*first_side)%1
    ready_run=0;phase=0;second_start=None;bridge_from=None;last_action=np.zeros(6);samples=[];events=[];active_start=env.robot.data.body_link_pos_w[0,env._feet_ids].detach().cpu().numpy()
    grounded=False;previous=False;air=peak=0.;landing=False;land_run=best_first=best_second=0;first_success=False;second_success=False
    for step in range(120):
     t=step*env.step_dt
     if phase==0:a=reference_action(first,step)
     else:
      elapsed=t-second_start
      responsive=state_action(1-first_side)
      if elapsed<bridge:
       alpha=elapsed/bridge;alpha=alpha*alpha*(3-2*alpha);a=(1-alpha)*bridge_from+alpha*responsive
      else:a=responsive
     action=torch.tensor(a[None,:],device=env.device,dtype=torch.float32);last_action=a.copy()
     _,_,terminated,truncated,_=env.step(action)
     keys=list(env._eval_snapshot);values=torch.stack([env._eval_snapshot[k][0].float() for k in keys]).detach().cpu().tolist();r=dict(zip(keys,values));terminal=bool(terminated[0] or truncated[0])
     side=first_side if phase==0 else 1-first_side;contact=bool(r[f'foot/{side}/contact']);other=bool(r[f'foot/{1-side}/contact']);height=r[f'foot/{side}/exact_sole_height_m'];safe=not terminal and r['tilt_deg']<25 and r['height_m']>.26
     positions=env.robot.data.body_link_pos_w[0,env._feet_ids].detach().cpu().numpy();advance=float(positions[side,0]-active_start[side,0]) if not terminal else None;lead=float(positions[side,0]-positions[1-side,0]) if not terminal else None
     if contact:grounded=True
     if not contact and grounded:air+=env.step_dt;peak=max(peak,height)
     touchdown=contact and not previous and grounded
     valid=bool(touchdown and air>=.05-1e-6 and peak>=.008 and safe and other and advance is not None and advance>=.01 and lead>=.005)
     if valid:
      landing=True;events.append({'step_number':phase+1,'side':side,'time_s':(step+1)*env.step_dt,'air_time_s':air,'max_air_height_m':peak,'foot_advance_m':advance,'foot_lead_m':lead,'tilt_deg':r['tilt_deg']})
     if contact:air=peak=0.
     land_run=land_run+1 if landing and contact and other and safe else 0
     if phase==0:
      best_first=max(best_first,land_run);first_success=first_success or best_first*env.step_dt>=.05-1e-6
     else:
      best_second=max(best_second,land_run);second_success=second_success or best_second*env.step_dt>=.05-1e-6
     if not contact:landing=False
     previous=contact
     r.update(time_s=(step+1)*env.step_dt,reference_step_number=phase+1,valid_step_touchdown=valid,active_swing_side=side,active_swing_advance_m=advance,active_foot_lead_m=lead,post_landing_both_s=land_run*env.step_dt);samples.append(r)
     if max(abs(v) for k,v in r.items() if k.startswith('joint/') and k.endswith('/torque_nm'))>7.5001:raise RuntimeError('Torque cap exceeded')
     if terminal:break
     forces=[r[f'foot/{i}/normal_force_z_n'] for i in (0,1)]
     share=forces[first_side]/max(1,sum(forces))
     ready=bool(safe and contact and other and first_success and share>=threshold and forces[first_side]>=.6*total_weight)
     ready_run=ready_run+1 if ready else 0
     r['first_support_load_share']=share;r['ready_load_run_s']=ready_run*env.step_dt
     if phase==0 and ready_run*env.step_dt>=dwell-1e-6:
      phase=1;second_start=(step+1)*env.step_dt;bridge_from=last_action.copy();active_start=positions.copy();grounded=other;previous=other;air=peak=0.;landing=False;land_run=0
     if phase==1 and (step+1)*env.step_dt>second_start+1.0:break
    entry={'first_swing_side':first_side,'dwell_s':dwell,'readiness_load_share':threshold,'bridge_s':bridge,'duration_s':len(samples)*env.step_dt,'first_step_success':first_success,'second_started':second_start is not None,'second_step_success':second_success,'two_steps_success':first_success and second_success,'best_first_post_landing_both_s':best_first*env.step_dt,'best_second_post_landing_both_s':best_second*env.step_dt,'landing_events':events,'max_tilt_deg':max(v['tilt_deg'] for v in samples),'terminated':terminal,
      'termination':{k:bool(samples[-1][k]) for k in ('height_fail','tilt_fail','knee_fail','timeout')}}
    label=f'first_{first_side}_threshold_{threshold}';(OUT/(label+'.json')).write_text(json.dumps(samples,indent=2));report['cases'].append(entry);save();print('RESULT',json.dumps(entry),flush=True)
 env.close()
except Exception:
 import traceback
 traceback.print_exc();raise
finally:
 save();app.close()
