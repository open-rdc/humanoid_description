"""Validate restored grounded starts and non-terminal step/goal transitions."""
from pathlib import Path
import sys,json,runpy,traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[1];PROFILE=sys.argv[1] if len(sys.argv)>1 else 'grounded'
if PROFILE not in ('grounded','advance','catch'):raise ValueError('Choose grounded or advance')
OUT=ROOT/('logs/diagnostics/forward_walk_validation' if PROFILE=='advance' else 'logs/diagnostics/catch_walk_validation' if PROFILE=='catch' else 'logs/diagnostics/grounded_walk_validation');OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile',PROFILE,'--num_envs','1','--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/grounded_walk_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='grounded_walk_validation_environment');app=ns['simulation_app']
import torch
from humanoid_step_reference import mirror_actions,reference_action
reference=np.array(json.loads((ROOT/'logs/diagnostics/coordinated_step/reference_actions.json').read_text())['actions'])
report={'scope':'Cold-contact restoration and independent scripted first-step transitions from prepared starts. No learned alternating walking is claimed.','cases':[]}
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=16;cfg.sim.device='cuda:1';cfg.seed=42;cfg.episode_length_s=4;cfg.target_forward_velocity=.05 if PROFILE in ('advance','catch') else .2;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01
 env=ns['Humanoid6DofEnv'](cfg=cfg);env.reset();task=env._landing_task;ids=torch.arange(16,device=env.device)
 env._reset_idx(ids);task.reset(ids,state_indices=ids);env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.physics_dt)
 expected=task.tensors['root_state'].clone();expected[:,:3]+=env.scene.env_origins
 torch.testing.assert_close(env.robot.data.root_state_w,expected,atol=1e-5,rtol=1e-5)
 torch.testing.assert_close(env.robot.data.joint_pos,task.tensors['joint_pos'],atol=1e-6,rtol=1e-5)
 torch.testing.assert_close(env.robot.data.joint_vel,task.tensors['joint_vel'],atol=1e-6,rtol=1e-5)
 for name in ('actions','raw_actions','previous_actions','previous_raw_actions'):torch.testing.assert_close(getattr(env,name),task.tensors[name])
 obs=env._get_observations()['policy'];assert obs.shape==(16,52 if PROFILE=='catch' else 46) and torch.isfinite(obs).all()
 assert not env.robot.permanent_wrench_composer.active
 # Initial contact/standing must not create completed steps or success.
 for _ in range(5):
  obs,reward,terminated,truncated,_=env.step(torch.zeros(16,6,device=env.device))
  assert torch.isfinite(obs['policy']).all() and torch.isfinite(reward).all()
  assert not (terminated|truncated).any();assert not task.completed_steps.any()
 # Restore identical initial states for the short reference probe.
 env._reset_idx(ids);task.reset(ids,state_indices=ids);env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.physics_dt)
 initial_goals=task.goal.clone();active=torch.ones(16,dtype=torch.bool,device=env.device)
 first_event=[None]*16;fail=[False]*16;max_torque=0.;seen_event=0
 for step in range(60):
  a=np.array([reference_action(reference if goal==0 else mirror_actions(reference),step) for goal in initial_goals.cpu().tolist()])
  previous_goal=task.goal.clone();previous_count=task.completed_steps.clone();previous_length=env.episode_length_buf.clone()
  obs,reward,terminated,truncated,_=env.step(torch.tensor(a,device=env.device,dtype=torch.float32))
  assert torch.isfinite(obs['policy']).all() and torch.isfinite(reward).all()
  assert not env.robot.permanent_wrench_composer.active
  max_torque=max(max_torque,float(env.robot.data.applied_torque[:,env._joint_ids].abs().max()));assert max_torque<=7.5001
  event=env._eval_snapshot['completed_step_event'] & active
  if event.any():
   assert not (terminated[event]|truncated[event]).any(),'Completed step incorrectly terminated episode'
   torch.testing.assert_close(task.goal[event],1-previous_goal[event])
   torch.testing.assert_close(task.completed_steps[event],previous_count[event]+1)
   torch.testing.assert_close(env.episode_length_buf[event],previous_length[event]+1)
   if PROFILE in ('advance','catch'):
    torch.testing.assert_close(task.step_origin[event],env.robot.data.root_pos_w[event])
    assert not task.support_slip[event].any() and not task.supported_air[event].any()
    assert (task.forward_steps<=task.completed_steps).all()
   seen_event+=int(event.sum())
  for i in range(16):
   if bool(event[i]) and first_event[i] is None:first_event[i]=(step+1)/60
   if bool(active[i] and (terminated[i]|truncated[i])):fail[i]=True
  active &= ~(terminated|truncated)
  # Stop observing an independent probe once its first goal transition was verified.
  active &= ~event
  if not active.any():break
 for i,s in enumerate(task.bank['states']):report['cases'].append({'state_index':i,'initial_goal':s['goal_swing_side'],'first_step_transition_time_s':first_event[i],'physical_failure_before_first_step':fail[i]})
 assert seen_event>0,'No physical first-step transition could be verified'
 assert all(any(c['first_step_transition_time_s'] is not None and c['initial_goal']==side for c in report['cases']) for side in (0,1))
 if PROFILE=='catch':
  com,centers,x,capture,target,front=task.geometry()
  support_x=x.gather(1,1-task.goal[:,None])[:,0]
  assert ((target-support_x>=.015-1e-5)&(target-support_x<=.06+1e-5)).all()
  report['bounded_targets_verified']=True
 report.update(passed=True,first_step_transitions=seen_event,max_torque_nm=max_torque,observation_shape=[16,52 if PROFILE=='catch' else 46],support_during_rollout=False)
 (OUT/'report.json').write_text(json.dumps(report,indent=2));print('GROUNDED WALK VALIDATION PASSED',json.dumps({k:v for k,v in report.items() if k!='cases'}),flush=True)
 env.close()
except Exception:
 traceback.print_exc();raise
finally:app.close()
