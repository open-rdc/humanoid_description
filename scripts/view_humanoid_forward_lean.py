"""Fixed-camera 0/2-degree torso-lean A/B test of the unchanged v15 policy."""
from pathlib import Path
import sys,json,runpy,time,traceback
ROOT=Path(__file__).resolve().parents[1]
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','advance','--num_envs','1','--device','cuda:0','--play','--play_steps','1','--eval_report','/tmp/lean_view_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='lean_view_environment');app=ns['simulation_app']
import torch
import omni.ui as ui
from humanoid_grounded_start import reset_nominal_start,prepare_grounded_start,release_support
poses={p['pitch_deg']:p for p in json.loads((ROOT/'logs/diagnostics/forward_lean/candidate_poses.json').read_text())}
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=1;cfg.sim.device='cuda:0';cfg.seed=42;cfg.episode_length_s=4;cfg.target_forward_velocity=.05;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01
 env=ns['Humanoid6DofEnv'](cfg=cfg);env.sim.set_render_mode(env.sim.RenderMode.FULL_RENDERING)
 wrapped=ns['RslRlVecEnvWrapper'](env);runner=ns['OnPolicyRunner'](wrapped,ns['create_runner_cfg'](),log_dir=None,device=env.device)
 checkpoint=ROOT/'logs/rsl_rl/humanoid_6dof_g1_walk_v15_advance_plusx/2026-11-23_06-48-47_797617/model_1499.pt'
 runner.load(str(checkpoint),load_optimizer=False,map_location=env.device);policy=runner.get_inference_policy(device=env.device)
 window=ui.Window('Torso lean comparison - FIXED camera',width=680,height=140)
 with window.frame:
  with ui.VStack():
   ui.Label('A/B TEST ONLY: same v15 policy; 0 deg / 2 deg torso reference.')
   ui.Label('Fixed side camera: +X is screen RIGHT. Support OFF during motion.')
   status=ui.Label('Preparing...')
   motion=ui.Label('No retraining. Reset between trials.')
 def camera():env.sim.set_camera_view(eye=(.15,-1.1,.55),target=(.15,0.,.30))
 def prep_frame(phase,step):
  status.text=f'{angle} deg | PREPARATION ONLY: temporary support'+(' tapering OFF' if step>=60 else '')
  time.sleep(env.step_dt)
 cycle=0
 print('LEAN A/B GUI READY: fixed camera, 0/2 deg, no policy retraining',flush=True)
 while app.is_running():
  angle=(0,2)[cycle%2];side=(cycle//2)%2;pose=poses[angle]
  q=torch.tensor([[pose['joint_positions'][n] for n in ns['CONTROLLED_JOINTS']]],device=env.device,dtype=torch.float32)
  env.robot.data.default_joint_pos[:,env._joint_ids]=q;env._default_controlled_joint_pos[:]=q
  env.robot.data.default_root_state[0,:3]=torch.tensor(pose['root_xyz'],device=env.device)
  env.robot.data.default_root_state[0,3:7]=torch.tensor(pose['root_quaternion_wxyz'],device=env.device)
  reset_nominal_start(env,[side]);camera();prepare_grounded_start(env,[True],render=True,on_frame=prep_frame);release_support(env.robot)
  task=env._landing_task;task.step_origin[:]=env.robot.data.root_pos_w;task.support_slip.zero_();task.supported_air.zero_();task.forward_steps.zero_();task.completed_steps.zero_();task.step_completed.zero_();env._gait_phase[:]=0. if side==0 else .5
  obs=wrapped.get_observations()
  print('LEAN TRIAL',angle,'first side',side,'support active',env.robot.permanent_wrench_composer.active,flush=True)
  for step in range(240):
   if not app.is_running():break
   started=time.perf_counter();status.text=f'{angle} deg | POLICY MOTION: support OFF'
   with torch.no_grad():actions=policy(obs)
   obs,_,done,_=wrapped.step(actions)
   r=env._eval_snapshot;motion.text=f'Root +X: {100*float(r["forward_distance_m"][0]):+.1f} cm | Steps: {int(r["completed_steps"][0])}'
   if env.robot.permanent_wrench_composer.active:raise RuntimeError('External support during policy motion')
   time.sleep(max(0,env.step_dt-(time.perf_counter()-started)))
   if done[0]:break
  cycle+=1
 env.close()
except KeyboardInterrupt:pass
except Exception:
 traceback.print_exc();raise
finally:app.close()
