"""Validate all recorded second-step starts with cold contact solver state."""
from pathlib import Path
import sys,runpy,json,traceback,math
ROOT=Path(__file__).resolve().parents[1]
PROFILE=sys.argv[1] if len(sys.argv)>1 else 'landing'
if PROFILE not in ('landing','lift'):raise ValueError('Choose landing or lift')
OUT=ROOT/('logs/diagnostics/landing_lift_reset_validation' if PROFILE=='lift' else 'logs/diagnostics/landing_reset_validation');OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile',PROFILE,'--num_envs','1','--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/landing_validation_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='landing_reset_validation_environment');app=ns['simulation_app']
import torch
report={'scope':'Exact serialized position, velocity and controller restoration, followed by five cold-contact physics steps. Contact solver impulses are not serialized. No learned second step is claimed.','cases':[]}
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=12;cfg.sim.device='cuda:1';cfg.seed=42;cfg.episode_length_s=2;cfg.target_forward_velocity=.2;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01
 env=ns['Humanoid6DofEnv'](cfg=cfg);env.reset();task=env._landing_task;ids=torch.arange(12,device=env.device)
 assert len(task.bank['states'])==12
 # Full environment reset clears sensor/event memory before deterministic bank selection.
 env._reset_idx(ids);task.reset(ids,state_indices=ids);env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.physics_dt)
 expected_root=task.tensors['root_state'].clone();expected_root[:,:3]+=env.scene.env_origins
 torch.testing.assert_close(env.robot.data.root_state_w,expected_root,atol=1e-5,rtol=1e-5)
 torch.testing.assert_close(env.robot.data.joint_pos,task.tensors['joint_pos'],atol=1e-6,rtol=1e-5)
 torch.testing.assert_close(env.robot.data.joint_vel,task.tensors['joint_vel'],atol=1e-6,rtol=1e-5)
 for name in ('actions','raw_actions','previous_actions','previous_raw_actions'):
  torch.testing.assert_close(getattr(env,name),task.tensors[name])
 torch.testing.assert_close(env._joint_targets,task.tensors['joint_targets'])
 obs=env._get_observations()['policy'];assert obs.shape==(12,46 if PROFILE=='lift' else 38) and torch.isfinite(obs).all()
 torch.testing.assert_close(obs[:,36:38],torch.nn.functional.one_hot(task.goals,2).float())
 limits=env.robot.data.joint_pos_limits
 assert ((env.robot.data.joint_pos>=limits[:,:,0]-.01)&(env.robot.data.joint_pos<=limits[:,:,1]+.01)).all()
 for i,state in enumerate(task.bank['states']):
  report['cases'].append({'index':i,'goal_side':state['goal_swing_side'],'source_step':state['source_step'],'serialized_state_restored':True,'steps':[]})
 # Continue the saved raw command, preserving filtered-action and target memory.
 command=task.tensors['raw_actions'].clone()
 for step in range(5):
  obs,reward,terminated,truncated,_=env.step(command)
  assert torch.isfinite(obs['policy']).all() and torch.isfinite(reward).all()
  assert not terminated.any() and not truncated.any(),f'Unexpected reset on continuation step {step+1}'
  assert not task.success.any(),'Reset contact must not produce second-step success'
  torque=float(env.robot.data.applied_torque[:,env._joint_ids].abs().max());assert torque<=7.5001
  for i in range(12):
   r={k:v[i].item() for k,v in env._eval_snapshot.items() if v.ndim==1}
   item={'step':step+1,'height_m':r['height_m'],'tilt_deg':r['tilt_deg'],'left_contact':bool(r['foot/0/contact']),'right_contact':bool(r['foot/1/contact']),
    'sole_height_m':[r[f'foot/{side}/exact_sole_height_m'] for side in (0,1)],'reward':float(reward[i]),'success':bool(task.success[i]),'max_torque_nm':torque}
   assert min(item['sole_height_m'])>-.01,f'Excessive initial penetration at state {i}'
   assert item['height_m']>.26 and item['tilt_deg']<25
   report['cases'][i]['steps'].append(item)
 report['passed']=True;report['observation_shape']=list(obs['policy'].shape);report['model_usd']=ns['USD_PATH']
 (OUT/'report.json').write_text(json.dumps(report,indent=2));print('LANDING RESET VALIDATION PASSED: 12 states, 5 physics-control steps each, observations match task, no false success/reset, torque <=7.5Nm',flush=True)
 env.close()
except Exception:
 traceback.print_exc();report['passed']=False;(OUT/'report.json').write_text(json.dumps(report,indent=2));raise
finally:app.close()
