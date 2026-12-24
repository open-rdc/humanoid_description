"""Show grounded preparation, support release and an independent scripted step."""
from pathlib import Path
import sys,runpy,json,time,traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','grip','--num_envs','1','--device','cuda:0','--play','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='grounded_start_view_environment');app=ns['simulation_app']
import torch
import omni.ui as ui
from humanoid_grounded_start import reset_nominal_start,prepare_grounded_start,release_support
from humanoid_step_reference import mirror_actions,reference_action
reference=np.array(json.loads((ROOT/'logs/diagnostics/coordinated_step/reference_actions.json').read_text())['actions'])
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=1;cfg.sim.device='cuda:0';cfg.seed=42;cfg.target_forward_velocity=.2;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01;cfg.episode_length_s=2
 env=ns['Humanoid6DofEnv'](cfg=cfg);env.sim.set_render_mode(env.sim.RenderMode.FULL_RENDERING)
 window=ui.Window('Grounded start test - temporary support',width=640,height=135)
 with window.frame:
  with ui.VStack():
   ui.Label('DIAGNOSTIC: scripted SINGLE step. Reset between trials.')
   ui.Label('Temporary support during PREPARATION ONLY. Motion is free base.')
   status=ui.Label('Preparing...')
 def camera():
  x,y,z=env.robot.data.root_pos_w[0].tolist();env.sim.set_camera_view(eye=(x+.9,y-1.,z+.55),target=(x,y,z))
 def prep_frame(phase,step):
  status.text='PREPARATION: '+('support tapering OFF' if step>=60 else 'temporary torso support + PD hold')
  camera();time.sleep(env.step_dt)
 cycle=0
 print('GROUNDED START GUI READY: temporary support, complete release, then scripted single step. NOT a learned walking result.',flush=True)
 while app.is_running():
  side=cycle%2;reset_nominal_start(env,[side]);camera()
  prepare_grounded_start(env,[True],render=True,on_frame=prep_frame)
  release_support(env.robot)
  loads=torch.stack([s.data.force_matrix_w[:,0,0,2] for s in env._foot_sensors],1)[0]
  ready=bool((loads>5).all() and env.robot.data.root_lin_vel_w[0].norm()<.05 and env.robot.data.root_ang_vel_w[0].norm()<.3)
  if not ready:raise RuntimeError('Grounded start did not settle; motion withheld')
  print('RELEASED',('LEFT' if side==0 else 'RIGHT'),'loads N',loads.tolist(),'support active',env.robot.permanent_wrench_composer.active,flush=True)
  tape=reference if side==0 else mirror_actions(reference)
  for step in range(60):
   if not app.is_running():break
   started=time.perf_counter();release_support(env.robot)
   status.text=('LEFT' if side==0 else 'RIGHT')+' STEP: support OFF; scripted diagnostic'
   action=torch.tensor(reference_action(tape,step)[None,:],device=env.device,dtype=torch.float32)
   _,_,terminated,truncated,_=env.step(action);camera()
   if env.robot.permanent_wrench_composer.active:raise RuntimeError('Support active during motion')
   time.sleep(max(0,env.step_dt-(time.perf_counter()-started)))
   if terminated[0] or truncated[0]:break
  cycle+=1
 env.close()
except KeyboardInterrupt:pass
except Exception:
 traceback.print_exc();raise
finally:app.close()
