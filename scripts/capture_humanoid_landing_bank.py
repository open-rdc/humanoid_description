"""Capture real first-landing states for a separate second-step training task."""
from pathlib import Path
import sys,runpy,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/g1_walk_v10_landing_plusx';OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','phase','--num_envs','1','--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/landing_bank_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='landing_bank_environment');app=ns['simulation_app']
import torch
from humanoid_step_reference import mirror_actions,reference_action
reference=json.loads((ROOT/'logs/diagnostics/coordinated_step/reference_actions.json').read_text());tape=np.asarray(reference['actions']);states=[]
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=1;cfg.sim.device='cuda:1';cfg.seed=42;cfg.target_forward_velocity=.2;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01
 env=ns['Humanoid6DofEnv'](cfg=cfg);total_weight=float(env.robot.root_physx_view.get_masses()[0].sum())*9.81
 for side in (0,1):
  env.reset();env._nominal_effort.zero_();env._gait_phase[:]=0;actions=tape if side==0 else mirror_actions(tape);landed=False
  for step in range(41):
   a=torch.tensor(reference_action(actions,step)[None,:],device=env.device,dtype=torch.float32)
   _,_,terminated,truncated,_=env.step(a);r={k:v[0].item() for k,v in env._eval_snapshot.items()}
   if terminated[0] or truncated[0]:break
   safe=r['tilt_deg']<20 and r['height_m']>.26
   if r[f'foot/{side}/touchdown'] and r[f'foot/{side}/touchdown_air_time_s']>=.05 and safe:landed=True
   loads=[r[f'foot/{i}/normal_force_z_n'] for i in (0,1)]
   if landed and step+1>=24 and (step+1)%3==0 and safe and r['double_support'] and sum(loads)>.7*total_weight:
    root=env.robot.data.root_state_w[0].detach().cpu().tolist();original_xy=root[:2];root[:2]=[0.,0.]
    state={'landed_side':side,'goal_swing_side':1-side,'source_step':step+1,'root_state':root,'source_root_xy':original_xy,
      'joint_pos':env.robot.data.joint_pos[0].detach().cpu().tolist(),'joint_vel':env.robot.data.joint_vel[0].detach().cpu().tolist(),
      'joint_targets':env._joint_targets[0].detach().cpu().tolist(),'actions':env.actions[0].detach().cpu().tolist(),'raw_actions':env.raw_actions[0].detach().cpu().tolist(),
      'previous_actions':env.previous_actions[0].detach().cpu().tolist(),'previous_raw_actions':env.previous_raw_actions[0].detach().cpu().tolist(),
      'gait_phase':float(env._gait_phase[0]),'foot_contact':[bool(r[f'foot/{i}/contact']) for i in (0,1)],'normal_forces_n':loads,'height_m':r['height_m'],'tilt_deg':r['tilt_deg']}
    states.append(state)
 result={'schema':1,'model_usd':ns['USD_PATH'],'joint_names':env.robot.joint_names,'controlled_joint_names':ns['CONTROLLED_JOINTS'],'states':states,
    'note':'Physical states from first landing plus 50..300ms of real double support. Only root XY translated to zero; pose, velocity, joint/controller memory retained. Contact solver warm-start impulses are not serialized.'}
 if not all(any(s['goal_swing_side']==side for s in states) for side in (0,1)):raise RuntimeError('No valid states for both goals')
 (OUT/'landing_states.json').write_text(json.dumps(result,indent=2));print('BANK',len(states),[sum(s['goal_swing_side']==i for s in states) for i in (0,1)],flush=True)
 env.close()
except Exception:
 import traceback
 traceback.print_exc();raise
finally:app.close()
