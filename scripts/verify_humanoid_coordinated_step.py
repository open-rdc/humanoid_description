"""Test a short six-joint coordinated action segment; free base, no added support."""
from pathlib import Path
import sys,runpy,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/diagnostics/coordinated_step_confirmation';OUT.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'scripts/train_humanoid_6dof.py'),'--task','g1','--g1_profile','phase','--num_envs','1','--headless','--device','cuda:1','--play','--play_steps','1','--eval_report','/tmp/coordinated_step_unused.json','--kit_args=--/renderer/multiGpu/enabled=false']
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='coordinated_step_environment');app=ns['simulation_app']
import torch
from humanoid_kinematics import HumanoidKinematics
from humanoid_step_reference import mirror_actions,reference_action
kin=HumanoidKinematics(ns['USD_PATH']);names=ns['CONTROLLED_JOINTS'];nom=np.array([ns['NOMINAL_JOINT_POS'][n] for n in names])
source=ROOT/'logs/diagnostics/swing_comparison/v8_with_root.json';rows=json.loads(source.read_text())['samples']
first_end=next(i for i in range(1,len(rows)) if rows[i]['episode_step']<=rows[i-1]['episode_step'])
land=next(i for i,r in enumerate(rows[:first_end]) if r['foot/0/touchdown'] and r.get('valid_forward_landing_count',0)>0)
end=min(first_end,land+9);tape=np.array([[r[f'joint/{n}/action'] for n in names] for r in rows[:end]])
_,_,initial_feet=kin.evaluate(dict(zip(names,nom)));nom_centers=np.array([p.mean(axis=0) for p in initial_feet]);reflection=np.diag([1.,-1.,1.]);errors=[]
for a in tape[::3]:
 original=kin.evaluate(dict(zip(names,nom+.25*a)))[2];mirrored=kin.evaluate(dict(zip(names,nom+.25*mirror_actions(a))))[2]
 original_centers=np.array([p.mean(axis=0) for p in original]);mirrored_centers=np.array([p.mean(axis=0) for p in mirrored])
 expected=nom_centers+(original_centers[::-1]-nom_centers[::-1])@reflection
 errors.append(float(np.linalg.norm(mirrored_centers-expected,axis=1).max()))
report={'model':ns['USD_PATH'],'source':str(source),'source_landing_index':land,'reference_frames':len(tape),'mirror_max_centroid_error_m':max(errors),
 'scope':'Short reference diagnostic using all six raw actions from one recorded left landing. Both sides start at the original nominal pose. No root teleport/external force/added gravity compensation/model/gain changes. Mirror checked geometrically; reflected dynamics need not match. Successful first step does not establish walking.', 'cases':[]}
(OUT/'reference_actions.json').write_text(json.dumps({'joint_names':names,'actions':tape.tolist(),'dt':1/60},indent=2))
def save():(OUT/'report.json').write_text(json.dumps(report,indent=2))
try:
 if max(errors)>.005:raise RuntimeError('Mirror correspondence too inaccurate for this diagnostic')
 cfg=ns['Humanoid6DofEnvCfg']();cfg.scene.num_envs=1;cfg.sim.device='cuda:1';cfg.seed=42;cfg.target_forward_velocity=.2;cfg.action_scale=(.25,)*6;cfg.march_clearance_m=.01
 env=ns['Humanoid6DofEnv'](cfg=cfg)
 for side in (0,1):
  reference=tape if side==0 else mirror_actions(tape)
  for amplitude in (1.,):
   for speed in (1.,):
    for repeat in range(2):
     env._nominal_effort.zero_();env.reset();env._gait_phase[:]=0
     initial=env.robot.data.body_link_pos_w[0,env._feet_ids].detach().cpu().numpy();samples=[];air=0;air_peak=0.;grounded=False;previous=False;landing=False;landing_run=best=0;success=False;max_height=0.
     seconds=len(reference)/60*speed+.2
     for step in range(round(seconds/env.step_dt)):
      action=torch.tensor(reference_action(reference,step,speed,amplitude)[None,:],device=env.device,dtype=torch.float32)
      _,_,terminated,truncated,_=env.step(action)
      keys=list(env._eval_snapshot);values=torch.stack([env._eval_snapshot[k][0].float() for k in keys]).detach().cpu().tolist();r=dict(zip(keys,values))
      terminal=bool(terminated[0] or truncated[0]);positions=env.robot.data.body_link_pos_w[0,env._feet_ids].detach().cpu().numpy()
      contact=bool(r[f'foot/{side}/contact']);other=bool(r[f'foot/{1-side}/contact']);height=r[f'foot/{side}/exact_sole_height_m']
      safe=not terminal and r['tilt_deg']<25 and r['height_m']>.26
      advance=float(positions[side,0]-initial[side,0]) if not terminal else None;lead=float(positions[side,0]-positions[1-side,0]) if not terminal else None
      if contact:grounded=True
      if not contact and grounded:air+=env.step_dt;air_peak=max(air_peak,height)
      if safe and other and not contact:max_height=max(max_height,height)
      touchdown=contact and not previous and grounded
      valid=bool(touchdown and air>=.05-1e-6 and air_peak>=.008 and safe and other and advance is not None and advance>=.01 and lead>=.005)
      if valid:landing=True
      if contact:air=0;air_peak=0.
      landing_run=landing_run+1 if landing and contact and other and safe else 0;best=max(best,landing_run)
      if best*env.step_dt>=.05-1e-6:success=True
      if not contact:landing=False
      previous=contact
      r.update(time_s=(step+1)*env.step_dt,foot_forward_advance_world_m=advance,foot_lead_world_m=lead,valid_forward_touchdown=valid,post_landing_safe_both_s=landing_run*env.step_dt);samples.append(r)
      if max(abs(v) for k,v in r.items() if k.startswith('joint/') and k.endswith('/torque_nm'))>7.5001:raise RuntimeError('Torque cap exceeded')
      if terminal:break
     label=f'side_{side}_repeat_{repeat}'
     entry={'label':label,'swing_side':side,'repeat':repeat,'amplitude':amplitude,'time_scale':speed,'duration_s':len(samples)*env.step_dt,
      'valid_touchdowns':sum(v['valid_forward_touchdown'] for v in samples),'best_safe_post_landing_both_s':best*env.step_dt,'successful_first_step':success,'max_supported_safe_air_height_m':max_height,
      'terminated':terminal,'max_tilt_deg':max(v['tilt_deg'] for v in samples)}
     (OUT/(label+'.json')).write_text(json.dumps(samples,indent=2));report['cases'].append(entry);save();print('RESULT',json.dumps(entry),flush=True)
 env.close()
except Exception:
 import traceback
 traceback.print_exc();raise
finally:
 save();app.close()
