"""Capture genuinely grounded, support-free starts for alternating-step learning."""
from pathlib import Path
import sys,json,runpy,traceback
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/g1_walk_v14_grounded_plusx';OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','grip','--num_envs','1','--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/grounded_bank_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='grounded_bank_environment');app=ns['simulation_app']
import torch
from humanoid_grounded_start import reset_nominal_start,prepare_grounded_start,release_support,SETTINGS
states=[]
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=2;cfg.sim.device='cuda:1';cfg.seed=42;cfg.episode_length_s=2;cfg.target_forward_velocity=.2;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01
 env=ns['Humanoid6DofEnv'](cfg=cfg);env.reset();reset_nominal_start(env,[0,1]);prepare_grounded_start(env,[True,True]);release_support(env.robot)
 for step in range(1,9):
  _,_,terminated,truncated,_=env.step(torch.zeros(2,6,device=env.device))
  assert not (terminated|truncated).any(),'Prepared zero-action start failed'
  release_support(env.robot)
  if step not in (1,3,5,7):continue
  loads=torch.stack([s.data.force_matrix_w[:,0,0,2].clamp(min=0) for s in env._foot_sensors],1)
  for i in range(2):
   assert (loads[i]>5).all() and env.robot.data.root_lin_vel_w[i].norm()<.05 and env.robot.data.root_ang_vel_w[i].norm()<.3
   root=env.robot.data.root_state_w[i].detach().cpu().tolist();root[0]-=float(env.scene.env_origins[i,0]);root[1]-=float(env.scene.env_origins[i,1]);source_xy=root[:2];root[:2]=[0.,0.]
   for goal in (0,1):
    state={'goal_swing_side':goal,'root_state':root,'source_root_xy':source_xy,'released_free_steps':step,'support_released':True,
       'joint_pos':env.robot.data.joint_pos[i].cpu().tolist(),'joint_vel':env.robot.data.joint_vel[i].cpu().tolist(),
       'joint_targets':env._joint_targets[i].cpu().tolist(),'actions':env.actions[i].cpu().tolist(),'raw_actions':env.raw_actions[i].cpu().tolist(),
       'previous_actions':env.previous_actions[i].cpu().tolist(),'previous_raw_actions':env.previous_raw_actions[i].cpu().tolist(),
       'gait_phase':0. if goal==0 else .5,'foot_contact':[True,True],'normal_forces_n':loads[i].cpu().tolist()}
    states.append(state)
 result={'schema':1,'kind':'grounded_prepared_start','model_usd':ns['USD_PATH'],'joint_names':env.robot.joint_names,'controlled_joint_names':ns['CONTROLLED_JOINTS'],
    'preparation_settings':SETTINGS,'states':states,'support_during_learning':False,
    'note':'Real PD-held preparation and finite torso support, fully removed before 1/3/5/7 additional free physics control steps. Root XY normalized only. Velocities retained, not zeroed. First goal balanced across both sides. Contact solver warm starts not serialized.'}
 (OUT/'landing_states.json').write_text(json.dumps(result,indent=2));print('GROUNDED BANK CAPTURED',len(states),'support-free states',flush=True)
 env.close()
except Exception:
 traceback.print_exc();raise
finally:app.close()
