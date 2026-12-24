"""Matched noise-free v11 policy probes on unchanged vs higher-friction soles."""
from pathlib import Path
import sys,json,runpy,traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[1];PROFILE=sys.argv[1] if len(sys.argv)>1 else 'grip'
if PROFILE not in ('lift','grip'):raise ValueError('Choose lift or grip')
OUT=ROOT/'logs/diagnostics/grip_comparison';OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile',PROFILE,'--num_envs','1','--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/grip_probe_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='grip_probe_environment');app=ns['simulation_app']
import torch
from pxr import UsdPhysics,UsdShade
from isaaclab.sim.utils import get_current_stage
report={'profile':PROFILE,'scope':'Same deterministic v11 policy, each of 12 recorded starts once. Changed friction is a physics probe, not a newly learned policy.','cases':[]}
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=12;cfg.sim.device='cuda:1';cfg.seed=42;cfg.episode_length_s=2;cfg.target_forward_velocity=.2;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01
 env=ns['Humanoid6DofEnv'](cfg=cfg);env.reset();task=env._landing_task;ids=torch.arange(12,device=env.device)
 report['foot_materials']={}
 for name in ('RP_Calf_Foot','RP_Calf_Foot2'):
  view=env.robot._physics_sim_view.create_rigid_body_view('/World/envs/env_0/HumanoidRobot/HumanoidRobot/'+name)
  props=view.get_material_properties()[0].cpu().numpy();report['foot_materials'][name]=props.tolist()
  if PROFILE=='grip':np.testing.assert_allclose(props,np.tile([1.,.8,0.],(len(props),1)),atol=1e-5)
 stage=get_current_stage();ground=stage.GetPrimAtPath(ns['get_first_matching_child_prim']('/World/ground',predicate=lambda p:p.GetTypeName()=='Plane').GetPath())
 material=UsdShade.MaterialBindingAPI(ground).ComputeBoundMaterial('physics')[0]
 physics=UsdPhysics.MaterialAPI(material.GetPrim());report['floor_material']={'static_friction':physics.GetStaticFrictionAttr().Get(),'dynamic_friction':physics.GetDynamicFrictionAttr().Get()}
 if PROFILE=='grip':assert abs(report['floor_material']['static_friction']-1)<1e-6
 wrapped=ns['RslRlVecEnvWrapper'](env);runner=ns['OnPolicyRunner'](wrapped,ns['create_runner_cfg'](),log_dir=None,device=env.device)
 checkpoint=ROOT/'logs/rsl_rl/humanoid_6dof_g1_walk_v11_lift_plusx/2026-11-23_00-49-57_377457/model_1499.pt'
 runner.load(str(checkpoint),load_optimizer=False,map_location=env.device);policy=runner.get_inference_policy(device=env.device)
 env._reset_idx(ids);task.reset(ids,state_indices=ids);env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.physics_dt)
 torch.testing.assert_close(env.robot.data.joint_pos,task.tensors['joint_pos'],atol=1e-6,rtol=1e-5)
 obs=wrapped.get_observations();assert obs['policy'].shape==(12,46) and torch.isfinite(obs['policy']).all()
 active=np.ones(12,dtype=bool);samples=[[] for _ in range(12)];max_torque=0.
 for step in range(90):
  with torch.no_grad():actions=policy(obs)
  obs,reward,done,_=wrapped.step(actions)
  assert torch.isfinite(obs['policy']).all() and torch.isfinite(reward).all()
  max_torque=max(max_torque,float(env.robot.data.applied_torque[:,env._joint_ids].abs().max()));assert max_torque<=7.5001
  keys=['height_m','tilt_deg','knee_fail','height_fail','tilt_fail','timeout','landing_success_event','qualified_goal_air']+[f'foot/{i}/{k}' for i in (0,1) for k in ('contact','slip_m_s','contact_point_valid','exact_sole_height_m')]
  values=torch.stack([env._eval_snapshot[k].float() for k in keys],1).detach().cpu().numpy();ends=done.detach().cpu().numpy().astype(bool)
  for i in range(12):
   if active[i]:samples[i].append(dict(zip(keys,values[i].tolist())))
  active &= ~ends
  if not active.any():break
 for i,rows in enumerate(samples):
  slips=[r[f'foot/{side}/slip_m_s'] for r in rows for side in (0,1) if r[f'foot/{side}/contact'] and r[f'foot/{side}/contact_point_valid']]
  report['cases'].append({'state_index':i,'goal_side':int(task.bank['states'][i]['goal_swing_side']),'success':any(r['landing_success_event'] for r in rows),'knee_fail':bool(rows[-1]['knee_fail']),'duration_s':len(rows)/60,'mean_contact_slip_m_s':float(np.mean(slips)) if slips else None,'samples':rows})
 report['mean_contact_slip_m_s']=float(np.mean([c['mean_contact_slip_m_s'] for c in report['cases'] if c['mean_contact_slip_m_s'] is not None]));report['successes']=sum(c['success'] for c in report['cases']);report['max_torque_nm']=max_torque;report['passed']=True
 (OUT/(PROFILE+'.json')).write_text(json.dumps(report,indent=2));print('GRIP PROBE PASSED',PROFILE,'slip',report['mean_contact_slip_m_s'],'successes',report['successes'],'torque',max_torque,flush=True)
 env.close()
except Exception:
 traceback.print_exc();raise
finally:app.close()
