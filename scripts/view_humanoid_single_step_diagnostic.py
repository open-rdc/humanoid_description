"""GUI viewer for the verified independent single-step references. No training."""
from pathlib import Path
import sys,runpy,json,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','phase','--num_envs','1','--device','cuda:0','--play','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='single_step_view_environment');app=ns['simulation_app']
import torch
import omni.ui as ui
from humanoid_step_reference import mirror_actions,reference_action
base=np.array(json.loads((ROOT/'logs/diagnostics/coordinated_step/reference_actions.json').read_text())['actions'])
try:
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=1;cfg.sim.device='cuda:0';cfg.target_forward_velocity=.2;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01
 env=ns['Humanoid6DofEnv'](cfg=cfg);env.sim.set_render_mode(env.sim.RenderMode.FULL_RENDERING)
 window=ui.Window('Verified SINGLE STEP diagnostic',width=530,height=120)
 with window.frame:
  with ui.VStack():
   ui.Label('Each trial starts from RESET. This is NOT continuous walking.')
   status=ui.Label('')
 cycle=0
 while app.is_running():
  side=cycle%2;reference=base if side==0 else mirror_actions(base)
  env.reset();env._gait_phase[:]=0;env._nominal_effort.zero_()
  status.text=('LEFT' if side==0 else 'RIGHT')+' step | initial state reset'
  env.sim.set_camera_view(eye=(.9,-1.,.85),target=(.05,0,.30))
  for _ in range(12):
   if not app.is_running():break
   env.sim.render();time.sleep(1/30)
  for step in range(round((len(base)/60+.2)/env.step_dt)):
   if not app.is_running():break
   started=time.perf_counter();status.text=('LEFT' if side==0 else 'RIGHT')+' single step | no reset during this step'
   action=torch.tensor(reference_action(reference,step)[None,:],device=env.device,dtype=torch.float32)
   _,_,terminated,truncated,_=env.step(action)
   if terminated[0] or truncated[0]:break
   time.sleep(max(0,env.step_dt-(time.perf_counter()-started)))
  cycle+=1
 env.close()
except KeyboardInterrupt:pass
finally:app.close()
