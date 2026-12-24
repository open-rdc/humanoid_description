"""Read-only comparison of policy and scripted swing logs, including FK consistency."""
from pathlib import Path
import json,numpy as np
from scipy.spatial.transform import Rotation
from isaaclab.app import AppLauncher
app=AppLauncher(headless=True,device='cuda:1',kit_args='--/renderer/multiGpu/enabled=false').app
from humanoid_kinematics import HumanoidKinematics
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/diagnostics/swing_comparison';OUT.mkdir(parents=True,exist_ok=True)
active=json.loads((ROOT/'models/ACTIVE_MODEL.json').read_text());kin=HumanoidKinematics(str(ROOT/'models'/active['snapshot']/'usd/humanoid_joint24_original_preview.usda'))
stance=json.loads((ROOT/'experiments/g1_walk_v8_exchange_plusx/stance.json').read_text());nom=stance['joint_positions'];names=['left_hip_motor_joint2','right_hip_motor_joint2','left_leg_joint2','right_leg_joint2','left_leg_joint18','right_leg_joint18'];nom_points=kin.evaluate(nom)[2];initial_h=stance['nominal_waist_height_m']
manual=OUT/'manual_with_root/side_0_clearance_0.015_time_0.4_gravity_adaptive.json'
sources={'policy_v6':ROOT/'logs/diagnostics/g1_v6_knee_m10/evaluation.json','policy_v8':OUT/'v8_with_root.json','policy_v9':ROOT/'logs/diagnostics/g1_v9_phase/evaluation.json','scripted_no_ff':ROOT/'logs/diagnostics/short_step/side_0_clearance_0.015_time_0.4_gravity_0.json','scripted_adaptive':manual}
report={'scope':'Same adopted physical model and nominal pose. Different commands and short recordings; observational comparison does not establish causation. Safe air means own foot not in contact, other foot in contact, torso tilt<25deg, waist>.26m, no termination. Sustained segment >=50ms.', 'datasets':{}}
def safe(v):return v['height_m']>.26 and v['tilt_deg']<25 and not any(v.get(k,False) for k in ('height_fail','tilt_fail','knee_fail','timeout'))
def decomposition(v,side):
 if 'root_quat_w' not in v:return None
 q={n:v[f'joint/{n}/position_rad'] for n in names};points=kin.evaluate(q)[2][side];qt={n:v[f'joint/{n}/target_rad'] for n in names};target_points=kin.evaluate(qt)[2][side]
 rotation=Rotation.from_quat([v['root_quat_'+n] for n in ('x','y','z','w')]).as_matrix();height=v['root_position_z']
 initial_min=float(nom_points[side][:,2].min());local_min=float(points[:,2].min());rotated_min=float((points@rotation.T)[:,2].min())
 predicted=height+rotated_min;recorded=v[f'foot/{side}/exact_sole_height_m']
 return {'predicted_sole_height_m':predicted,'recorded_sole_height_m':recorded,'fk_error_m':predicted-recorded,
   'initial_sole_height_m':initial_h+initial_min,'waist_translation_contribution_m':height-initial_h,
   'joint_configuration_at_upright_contribution_m':local_min-initial_min,'root_rotation_contribution_m':rotated_min-local_min,
   'same_root_target_joint_counterfactual_height_m':height+float((target_points@rotation.T)[:,2].min()),
   'note':'Additive decomposition depends on order. Joint term assumes upright root; rotation term includes interaction. Counterfactual is geometric, not an executable balance state.'}
try:
 for label,path in sources.items():
  data=json.loads(path.read_text());rows=data['samples'] if isinstance(data,dict) else data
  good=[v for v in rows if safe(v)];entry={'source':str(path),'frames':len(rows),'safe_frames':len(good),'feet':{},'joint_safe_stats':{}}
  for n in names:
   if good:
    target=np.array([v[f'joint/{n}/target_rad'] for v in good]);actual=np.array([v[f'joint/{n}/position_rad'] for v in good]);velocity=np.array([v[f'joint/{n}/velocity_rad_s'] for v in good])
    entry['joint_safe_stats'][n]={'actual_min_max_deg':np.rad2deg([actual.min(),actual.max()]).tolist(),'target_min_max_deg':np.rad2deg([target.min(),target.max()]).tolist(),'tracking_rms_deg':float(np.rad2deg(np.sqrt(np.mean((target-actual)**2)))),'velocity_rms_rad_s':float(np.sqrt(np.mean(velocity**2)))}
  for side in (0,1):
   candidates=[(i,v) for i,v in enumerate(rows) if safe(v) and not v[f'foot/{side}/contact'] and v[f'foot/{1-side}/contact']]
   segments=[];run=[];previous=None
   for i,v in enumerate(rows):
    eligible=safe(v) and not v[f'foot/{side}/contact'] and v[f'foot/{1-side}/contact']
    boundary=previous is not None and v['episode_step']<=previous
    if run and (not eligible or boundary):segments.append(run);run=[]
    if eligible:run.append(i)
    previous=v['episode_step']
   if run:segments.append(run)
   sustained=[seg for seg in segments if len(seg)>=3]
   result={'safe_supported_air_fraction':len(candidates)/max(1,len(good)),'sustained_safe_air_segments':len(sustained),'max_sustained_safe_air_s':max((len(seg)/60 for seg in sustained),default=0)}
   if candidates:
    index,peak=max(candidates,key=lambda x:x[1][f'foot/{side}/exact_sole_height_m'])
    result.update(peak_index=index,peak_height_m=peak[f'foot/{side}/exact_sole_height_m'],peak_episode_step=peak['episode_step'],peak_waist_height_m=peak['height_m'],peak_tilt_deg=peak['tilt_deg'],
       peak_actual_joint_deg=np.rad2deg([peak[f'joint/{n}/position_rad'] for n in names]).tolist(),peak_target_joint_deg=np.rad2deg([peak[f'joint/{n}/target_rad'] for n in names]).tolist(),
       peak_joint_torque_nm=[peak[f'joint/{n}/torque_nm'] for n in names],decomposition=decomposition(peak,side))
   entry['feet'][str(side)]=result
  if label=='scripted_adaptive':
   peak=min(rows,key=lambda v:abs(v['time_s']-.35));entry['scheduled_peak']={'time_s':peak['time_s'],'recorded_height_m':peak['foot/0/exact_sole_height_m'],'waist_height_m':peak['height_m'],'decomposition':decomposition(peak,0)}
  if 'root_quat_w' in rows[0]:
   errors=[]
   for v in good[::5]:
    for side in (0,1):errors.append(abs(decomposition(v,side)['fk_error_m']))
   entry['sampled_max_fk_error_m']=max(errors,default=0)
  report['datasets'][label]=entry
 (OUT/'analysis.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
finally:app.close()
