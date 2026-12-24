"""Compare immediate nominal starts against temporary supported ground settling."""
from pathlib import Path
import sys,json,runpy,traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/diagnostics/grounded_start';OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','grip','--num_envs','1','--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/grounded_start_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='grounded_start_environment');app=ns['simulation_app']
import torch
from humanoid_grounded_start import reset_nominal_start,prepare_grounded_start,release_support
from humanoid_step_reference import mirror_actions,reference_action
reference=np.array(json.loads((ROOT/'logs/diagnostics/coordinated_step/reference_actions.json').read_text())['actions'])
report={'scope':'Diagnostic only. Same nominal PD pose, original model/motors, high-friction floor. Preparation uses finite external support for 1.0s plus 0.2s taper, completely removed before zero-action or reference motion. No root teleports after initialization, no support during motion. Reference is a verified short independent step, not a trained walking policy.','cases':[]}
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=4;cfg.sim.device='cuda:1';cfg.seed=42;cfg.episode_length_s=2;cfg.target_forward_velocity=.2;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01
 env=ns['Humanoid6DofEnv'](cfg=cfg);env.reset();sides=[0,1,0,1]
 for mode in ('zero','reference'):
  for prepared in (False,True):
   reset_nominal_start(env,sides)
   stages=prepare_grounded_start(env,[True]*4) if prepared else []
   loads=torch.stack([s.data.force_matrix_w[:,0,0,2].clamp(min=0) for s in env._foot_sensors],1)
   release_state={'foot_load_n':loads.cpu().tolist(),'root_speed_m_s':env.robot.data.root_lin_vel_w.norm(dim=1).cpu().tolist(),'angular_speed_rad_s':env.robot.data.root_ang_vel_w.norm(dim=1).cpu().tolist(),'both_grounded':(loads>5).all(1).cpu().tolist()}
   active=np.ones(4,dtype=bool);samples=[[] for _ in sides]
   for step in range(60):
    release_support(env.robot)
    a=np.array([reference_action(reference if side==0 else mirror_actions(reference),step) for side in sides]) if mode=='reference' else np.zeros((4,6))
    _,reward,terminated,truncated,_=env.step(torch.tensor(a,device=env.device,dtype=torch.float32))
    assert torch.isfinite(reward).all();assert env.robot.data.applied_torque[:,env._joint_ids].abs().max()<=7.5001
    assert not env.robot.permanent_wrench_composer.active
    keys=['height_m','tilt_deg','height_fail','tilt_fail','knee_fail','landing_success_event','valid_forward_landing_count']+[f'foot/{i}/{k}' for i in (0,1) for k in ('contact','exact_sole_height_m','slip_m_s')]
    values=torch.stack([env._eval_snapshot[k].float() for k in keys],1).cpu().numpy();ends=(terminated|truncated).cpu().numpy()
    for i in range(4):
     if active[i]:samples[i].append(dict(zip(keys,values[i].tolist())))
    active &= ~ends
    if not active.any():break
   for i,side in enumerate(sides):
    rows=samples[i];last=rows[-1]
    report['cases'].append({'mode':mode,'prepared':prepared,'repeat':i//2,'goal_side':side,'release':{k:v[i] for k,v in release_state.items()},'preparation':stages,'free_duration_s':len(rows)/60,'successful_first_step':any(r['landing_success_event'] for r in rows),'failure_reasons':[k for k in ('height_fail','tilt_fail','knee_fail') if last[k]],'max_tilt_first_100ms_deg':max(r['tilt_deg'] for r in rows[:6]),'max_clearance_m':max(r[f'foot/{side}/exact_sole_height_m'] for r in rows),'samples':rows})
 report['passed']=True;(OUT/'report.json').write_text(json.dumps(report,indent=2))
 for c in report['cases']:print('START RESULT',json.dumps({k:v for k,v in c.items() if k not in ('samples','preparation')}),flush=True)
 env.close()
except Exception:
 traceback.print_exc();raise
finally:app.close()
