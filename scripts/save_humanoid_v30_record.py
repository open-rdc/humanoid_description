"""Save v30 pace/line/control evaluation against v29;no learning."""
from pathlib import Path
import csv,json,shutil,hashlib,tarfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'records/v30_walk_20261202';OUT.mkdir(parents=True,exist_ok=True)
RUN=ROOT/'logs/rsl_rl/humanoid_6dof_g1_walk_v30_pace_plusx/2026-12-01_13-00-25_058905';EVAL=ROOT/'records/v30_robust_120s_20261202'
for name in ('evaluation','training','source','model'):(OUT/name).mkdir(exist_ok=True)
for p in RUN.iterdir():
 if p.is_file() and (p.suffix in ('.json','.py','.txt','.sh') or p.name=='model_1499.pt' or p.name.startswith('events.out')):shutil.copy2(p,OUT/('source' if p.suffix=='.py' else 'training')/p.name)
for p in EVAL.iterdir():
 if p.is_file():shutil.copy2(p,OUT/'evaluation'/p.name)
shutil.copytree(ROOT/'models/humanoid_joint24_roll_m40_knee_m10_70_20261122',OUT/'model/snapshot',dirs_exist_ok=True)
shutil.copy2('/tmp/humanoid_g1_walk_v30_pace_training.log',OUT/'training/training.log')
for name in ('save_humanoid_v30_record.py','evaluate_humanoid_v30_robust_120s.py','summarize_humanoid_v30_robust_120s.py','play_humanoid_6dof.py'):shutil.copy2(ROOT/'scripts'/name,OUT/'source'/name)
r=json.loads((EVAL/'report.json').read_text());b=json.loads((ROOT/'records/v29_robust_120s_20261201/report.json').read_text());rows=list(csv.DictReader((EVAL/'trajectories.csv').open()));base={c['case_id']:c for c in b['cases']};survivors=[c for c in r['cases'] if c['reached_120s']];paired=[c for c in survivors if base[c['case_id']]['reached_120s']]
median=lambda values:float(np.median(values)) if len(values) else None
summary={'scope':'Fixed4 original starts[0,3,5,15] x4 prescribed conditions,one rollout each,120s limit,seed42. No learning or external support. Each actor keeps trained observations/reward;automatic training reset/material variation disabled to avoid double randomization. Not a statistical success probability.',
 'v29_reached_120s':sum(c['reached_120s'] for c in b['cases']),'v30_reached_120s':len(survivors),
 'v30_condition_summary':r['condition_summary'],'v30_survivor_median_forward_m':median([c['forward_m'] for c in survivors]),
 'v30_survivor_median_speed_m_s':median([c['forward_m']/c['duration_s'] for c in survivors]),
 'v30_survivor_median_abs_lateral_end_m':median([abs(c['lateral_end_m']) for c in survivors]),
 'v30_survivor_median_max_abs_lateral_m':median([c['max_abs_lateral_m'] for c in survivors]),
 'paired_120s_cases':{'case_ids':[c['case_id'] for c in paired],
  'v29_median_speed_m_s':median([base[c['case_id']]['forward_m']/base[c['case_id']]['duration_s'] for c in paired]),
  'v30_median_speed_m_s':median([c['forward_m']/c['duration_s'] for c in paired]),
  'v29_median_abs_lateral_end_m':median([abs(base[c['case_id']]['lateral_end_m']) for c in paired]),
  'v30_median_abs_lateral_end_m':median([abs(c['lateral_end_m']) for c in paired]),
  'v29_median_max_abs_lateral_m':median([base[c['case_id']]['max_abs_lateral_m'] for c in paired]),
  'v30_median_max_abs_lateral_m':median([c['max_abs_lateral_m'] for c in paired])},
 'failure_cases':[c for c in r['cases'] if not c['reached_120s']]}
phases=[]
for lo,hi in ((0,40),(40,80),(80,120)):
 cases=[]
 for c in r['cases']:
  a=[x for x in rows if int(x['case_id'])==c['case_id'] and max(lo,1/60)<=float(x['time_s'])<=hi]
  if len(a)>1:
   dt=float(a[-1]['time_s'])-float(a[0]['time_s']);delta=float(a[-1]['forward_distance_m'])-float(a[0]['forward_distance_m'])
   cases.append({'case_id':c['case_id'],'observed_s':dt,'forward_delta_m':delta,'mean_forward_m_s':delta/dt,'loaded_step_events':float(a[-1]['continue_count'])-float(a[0]['continue_count'])})
 phases.append({'start_s':lo,'end_s':hi,'cases':cases})
summary['phase_metrics']=phases
steady=[x for x in rows if float(x['time_s'])>=2]
summary['v30_com_speed_mae_m_s_after_2s']=float(np.mean([abs(float(x['pace_com_forward_m_s'])-.12) for x in steady])) if steady else None
names=['left_hip_motor_joint2','right_hip_motor_joint2','left_leg_joint2','right_leg_joint2','left_leg_joint18','right_leg_joint18']
torque={}
for name in names:
 values=np.array([float(x[f'joint/{name}/torque_nm']) for x in rows]);limit=np.array([float(x[f'joint/{name}/torque_limit_nm']) for x in rows]);torque[name]={'rms_nm':float(np.sqrt(np.mean(values**2))),'peak_abs_nm':float(abs(values).max()),'near_limit_fraction':float(np.mean(abs(values)>=.95*limit))}
summary['v30_applied_torque']=torque;summary['v30_loaded_contact_mean_slip_m_s']=[]
for side in (0,1):
 values=[float(x[f'foot/{side}/slip_m_s']) for x in rows if float(x[f'foot/{side}/normal_force_z_n'])>10];summary['v30_loaded_contact_mean_slip_m_s'].append(float(np.mean(values)) if values else None)
paired_ids={c['case_id'] for c in paired}
def paired_controls(iterator):
 stats={n:{'squared':0.,'near':0,'n':0} for n in names};slip_sum=[0.,0.];slip_n=[0,0]
 for row in iterator:
  if int(row['case_id']) not in paired_ids:continue
  for name in names:
   value=abs(float(row[f'joint/{name}/torque_nm']));limit=float(row[f'joint/{name}/torque_limit_nm']);a=stats[name];a['squared']+=value*value;a['near']+=value>=.95*limit;a['n']+=1
  for side in (0,1):
   if float(row[f'foot/{side}/normal_force_z_n'])>10:slip_sum[side]+=float(row[f'foot/{side}/slip_m_s']);slip_n[side]+=1
 return {'joint_torque':{n:{'rms_nm':float(np.sqrt(v['squared']/v['n'])),'near_limit_fraction':v['near']/v['n']} for n,v in stats.items() if v['n']},'loaded_contact_mean_slip_m_s':[slip_sum[i]/slip_n[i] if slip_n[i] else None for i in (0,1)]}
with (ROOT/'records/v29_robust_120s_20261201/trajectories.csv').open() as f:old_control=paired_controls(csv.DictReader(f))
summary['paired_control_review']={'case_ids':sorted(paired_ids),'v29':old_control,'v30':paired_controls(rows),'scope':'Only the same cases completing120s under both actors;descriptive comparison,not hardware qualification.'}
summary['control_metric_scope']='Simulated torque and loaded-contact(normal force>10N) slip over available pre-reset samples. Not hardware thermal/electrical qualification;early failures change sample duration.'
(OUT/'summary.json').write_text(json.dumps(summary,indent=2))
ea=EventAccumulator(str(RUN),size_guidance={'scalars':0});ea.Reload()
with (OUT/'training/scalars.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['tag','iteration','wall_time','value'])
 for tag in ea.Tags()['scalars']:
  for e in ea.Scalars(tag):w.writerow([tag,e.step,e.wall_time,e.value])
fig,axes=plt.subplots(2,2,figsize=(11,8))
for ax,tag,label,factor in zip(axes.flat,['Train/mean_episode_length','Pace/com_forward_velocity_m_s','Line/abs_offset_m','Pace/abs_speed_error_m_s'],['Mean training duration(s)','Mean COM forward velocity(m/s)','Mean absolute line offset(m)','Mean absolute COM speed error(m/s)'],[1/60,1,1,1]):
 es=ea.Scalars(tag);x=np.array([e.step for e in es]);y=np.array([e.value for e in es])*factor;ax.plot(x,y,alpha=.25)
 if len(y)>=50:ax.plot(x[49:],np.convolve(y,np.ones(50)/50,'valid'))
 for switch in (500,1000):ax.axvline(switch,color='gray',linestyle='--')
 ax.set_title(label);ax.set_xlabel('Learning iteration');ax.grid(alpha=.25)
fig.suptitle('v30:30s ->60s ->120s curriculum;raw and50-update mean');fig.tight_layout();fig.savefig(OUT/'training/learning_curves.png',dpi=150);fig.savefig(OUT/'training/learning_curves.pdf');plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(11,4));labels=['L roll','R roll','L pitch','R pitch','L knee','R knee'];axes[0].bar(labels,[torque[n]['rms_nm'] for n in names]);axes[0].axhline(7.5,color='red',linestyle='--');axes[0].set_ylabel('RMS simulated torque(Nm)');axes[1].bar(labels,[100*torque[n]['near_limit_fraction'] for n in names]);axes[1].set_ylabel('Samples at >=95% torque cap(%)');fig.tight_layout();fig.savefig(OUT/'evaluation/torque_review.png',dpi=150);plt.close(fig)
(OUT/'README.txt').write_text('v30 歩行確認 /2026-12-02\n4姿勢×通常・初期向き±1度・ロボット摩擦±10%・両方、計16ケース。120秒上限(119.983秒)。v29と同じ手動指定条件。v30の観測・報酬を保持し、自動ランダム化を停止して条件を二重変更しない。外部支持・追加学習なし。\nsummary.jsonに継続、速度、横ずれ、トルクと接地滑りを保存。比較は両モデルで120秒到達した同じケースを使用。固定少数例であり統計的成功率ではない。\nトルクはシミュレーション上の値で、実機の熱・電力を保証しない。接地滑りは法線荷重10N超のサンプル。前進距離から求める平均速度と、報酬に使う瞬間COM速度誤差は別の指標。\n学習ログ・グラフ・元CSV・設定・学習時コード・最終モデル・モデルスナップショットを保存。他PCでの単独実行は未確認、USDに元ワークスペースへの参照が残る場合がある。\n')
(OUT/'replay.sh').write_text(f'#!/usr/bin/env bash\nset -e\ncd {ROOT}\nenv -u XAUTHORITY DISPLAY=:1 /isaac-sim/python.sh scripts/play_humanoid_6dof.py --task g1 --num_envs 1 --device cuda:0 --checkpoint {RUN.relative_to(ROOT)}/model_1499.pt --play_debug --kit_args=--/renderer/multiGpu/enabled=false\n')
(OUT/'report.html').write_text(f'<!doctype html><meta charset="utf-8"><title>v30 歩行確認</title><body style="max-width:1100px;margin:30px auto;font-family:sans-serif"><h1>v30 歩行確認</h1><p>4姿勢×4条件中{len(survivors)}/16ケースが120秒に到達。目標速度0.12m/s。</p><p><a href="summary.json">v29との比較・トルク・滑り</a> / <a href="README.txt">測定条件</a> / <a href="replay.sh">GUI再生</a></p><img style="width:100%" src="evaluation/screening_120s.png"><h2>トルク</h2><img style="width:100%" src="evaluation/torque_review.png"><h2>学習曲線</h2><img style="width:100%" src="training/learning_curves.png"></body>')
manifest={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256.json'};(OUT/'SHA256.json').write_text(json.dumps(manifest,indent=2))
with tarfile.open(OUT.with_suffix('.tar.gz'),'w:gz') as tar:tar.add(OUT,arcname=OUT.name)
assert all(hashlib.sha256((OUT/k).read_bytes()).hexdigest()==v for k,v in manifest.items())
print('V30 RECORD SAVED AND VERIFIED',OUT);print(json.dumps({k:v for k,v in summary.items() if k not in ('phase_metrics','failure_cases')},indent=2))
