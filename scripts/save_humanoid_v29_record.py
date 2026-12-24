"""Archive measured v29/v27 comparison; no learning or policy mutation."""
from pathlib import Path
import csv,json,shutil,hashlib,tarfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'records/v29_walk_20261201';OUT.mkdir(parents=True,exist_ok=True)
RUN=ROOT/'logs/rsl_rl/humanoid_6dof_g1_walk_v29_recenter_plusx/2026-11-30_00-32-56_364149';EVAL=ROOT/'records/v29_robust_120s_20261201'
for name in ('evaluation','training','source','model'):(OUT/name).mkdir(exist_ok=True)
for p in RUN.iterdir():
 if p.is_file() and (p.suffix in ('.json','.py','.txt','.sh') or p.name=='model_1499.pt' or p.name.startswith('events.out')):shutil.copy2(p,OUT/('source' if p.suffix=='.py' else 'training')/p.name)
for p in EVAL.iterdir():
 if p.is_file():shutil.copy2(p,OUT/'evaluation'/p.name)
shutil.copytree(ROOT/'models/humanoid_joint24_roll_m40_knee_m10_70_20261122',OUT/'model/snapshot',dirs_exist_ok=True)
shutil.copy2('/tmp/humanoid_g1_walk_v29_recenter_training.log',OUT/'training/training.log')
for n in ('save_humanoid_v29_record.py','evaluate_humanoid_v29_robust_120s.py','summarize_humanoid_v29_robust_120s.py','play_humanoid_6dof.py'):shutil.copy2(ROOT/'scripts'/n,OUT/'source'/n)
r=json.loads((EVAL/'report.json').read_text());base=json.loads((ROOT/'records/v27_robust_120s_20261128/report.json').read_text());rows=list(csv.DictReader((EVAL/'trajectories.csv').open()));cases=r['cases'];survived=[c for c in cases if c['reached_120s']]
summary={'scope':'Matched screening:4 original starts[0,3,5,15] x4 conditions,one rollout each,120s limit,seed42. No learning or support. Not16 distinct initial poses or a statistical success rate. Each actor retains its trained observation representation; v29 uses PrescribedRecenterTask to disable automatic reset/material variation, then applies the same manual scenarios as v27/v28.',
 'v27_condition_summary':base['condition_summary'],'v29_condition_summary':r['condition_summary'],
 'v27_total_reached_120s':sum(c['reached_120s'] for c in base['cases']),'v29_total_reached_120s':len(survived),
 'v29_median_duration_s':float(np.median([c['duration_s'] for c in cases])),
 'v29_survivor_median_forward_m':float(np.median([c['forward_m'] for c in survived])) if survived else None,
 'v29_survivor_median_speed_m_s':float(np.median([c['forward_m']/c['duration_s'] for c in survived])) if survived else None,
 'failure_cases':[c for c in cases if not c['reached_120s']]}
base_by_id={c['case_id']:c for c in base['cases']}
common=[c for c in cases if c['reached_120s'] and base_by_id[c['case_id']]['reached_120s']]
summary['matched_120s_survivors']={'case_ids':[c['case_id'] for c in common],
 'v27_median_abs_lateral_end_m':float(np.median([abs(base_by_id[c['case_id']]['lateral_end_m']) for c in common])) if common else None,
 'v29_median_abs_lateral_end_m':float(np.median([abs(c['lateral_end_m']) for c in common])) if common else None,
 'v27_median_max_abs_lateral_m':float(np.median([base_by_id[c['case_id']]['max_abs_lateral_m'] for c in common])) if common else None,
 'v29_median_max_abs_lateral_m':float(np.median([c['max_abs_lateral_m'] for c in common])) if common else None,
 'scope':'Only paired cases surviving120s under both actors; descriptive matched subset,not all-case causal estimate.'}
v28=json.loads((ROOT/'records/v28_robust_120s_20261130/report.json').read_text())
summary['v28_condition_summary']=v28['condition_summary']
summary['v28_total_reached_120s']=sum(c['reached_120s'] for c in v28['cases'])
v28_by_id={c['case_id']:c for c in v28['cases']}
common_v28=[c for c in cases if c['reached_120s'] and v28_by_id[c['case_id']]['reached_120s']]
summary['matched_v28_v29_120s_survivors']={'case_ids':[c['case_id'] for c in common_v28],
 'v28_median_abs_lateral_end_m':float(np.median([abs(v28_by_id[c['case_id']]['lateral_end_m']) for c in common_v28])) if common_v28 else None,
 'v29_median_abs_lateral_end_m':float(np.median([abs(c['lateral_end_m']) for c in common_v28])) if common_v28 else None,
 'v28_median_max_abs_lateral_m':float(np.median([v28_by_id[c['case_id']]['max_abs_lateral_m'] for c in common_v28])) if common_v28 else None,
 'v29_median_max_abs_lateral_m':float(np.median([c['max_abs_lateral_m'] for c in common_v28])) if common_v28 else None,
 'scope':'Paired cases surviving120s under both v28/v29,descriptive fixed subset.'}
phase_summary=[]
for lo,hi in ((0,40),(40,80),(80,120)):
 per_case=[]
 for c in cases:
  a=[x for x in rows if int(x['case_id'])==c['case_id'] and max(lo,1/60)<=float(x['time_s'])<=hi]
  if len(a)>1:
   duration=float(a[-1]['time_s'])-float(a[0]['time_s']);delta=float(a[-1]['forward_distance_m'])-float(a[0]['forward_distance_m'])
   per_case.append({'case_id':c['case_id'],'observed_s':duration,'forward_delta_m':delta,'mean_forward_m_s':delta/duration,'loaded_step_events':float(a[-1]['continue_count'])-float(a[0]['continue_count'])})
 phase_summary.append({'start_s':lo,'end_s':hi,'cases':per_case})
summary['walking_phase_metrics']=phase_summary
intervals=[]
for lo,hi in ((0,40),(40,80),(80,120)):
 a=[x for x in rows if lo<=float(x['time_s'])<hi];values=[]
 for x in a:
  for side in (0,1):
   if float(x[f'foot/{side}/normal_force_z_n'])>10:values.append(float(x[f'foot/{side}/slip_m_s']))
 intervals.append({'start_s':lo,'end_s':hi,'loaded_contact_mean_slip_m_s':float(np.mean(values)) if values else None,'scope':'Available active-case samples only; later windows exclude early failures.'})
summary['slip_diagnostics']=intervals;(OUT/'summary.json').write_text(json.dumps(summary,indent=2))
ea=EventAccumulator(str(RUN),size_guidance={'scalars':0});ea.Reload()
with (OUT/'training/scalars.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['tag','iteration','wall_time','value'])
 for tag in ea.Tags()['scalars']:
  for e in ea.Scalars(tag):w.writerow([tag,e.step,e.wall_time,e.value])
fig,axes=plt.subplots(2,2,figsize=(11,8))
for ax,tag,label,factor in zip(axes.flat,['Train/mean_episode_length','Straight/forward_velocity_m_s','Line/abs_offset_m','Line/abs_heading_deg'],['Mean training duration(s)','Mean forward velocity(m/s)','Mean absolute line offset(m)','Mean absolute heading error(deg)'],[1/60,1,1,1]):
 es=ea.Scalars(tag);x=np.array([e.step for e in es]);y=np.array([e.value for e in es])*factor;ax.plot(x,y,alpha=.25)
 if len(y)>=50:ax.plot(x[49:],np.convolve(y,np.ones(50)/50,'valid'))
 for switch in (500,1000):ax.axvline(switch,color='gray',linestyle='--')
 ax.set_title(label);ax.set_xlabel('Learning iteration');ax.grid(alpha=.25)
fig.suptitle('v29:30s ->60s ->120s curriculum;raw and50-update mean');fig.tight_layout();fig.savefig(OUT/'training/learning_curves.png',dpi=150);fig.savefig(OUT/'training/learning_curves.pdf');plt.close(fig)
(OUT/'replay.sh').write_text(f'#!/usr/bin/env bash\nset -e\ncd {ROOT}\nenv -u XAUTHORITY DISPLAY=:1 /isaac-sim/python.sh scripts/play_humanoid_6dof.py --task g1 --num_envs 1 --device cuda:0 --checkpoint {RUN.relative_to(ROOT)}/model_1499.pt --play_debug --kit_args=--/renderer/multiGpu/enabled=false\n')
(OUT/'README.txt').write_text('v29 検証・保存記録 /2026-11-30\n4姿勢x通常・初期向き±1度・ロボット摩擦±10%・両方、計16ケース。120秒上限(119.983秒)。v27と同じ試験。外部支持・追加学習なし。\n評価はv29の観測・報酬を保ったPrescribedRecenterTaskで自動変化を止め、v27/v28と同じ摩擦と向きを明示指定する。\n結果はsummary.jsonおよびevaluation/report.jsonに保存。到達率は固定少数例の結果で、一般的な成功確率ではない。前進距離は初期方向への射影、横ずれはそれに垂直な距離。歩数は荷重確認付き交互着地イベント。\n描画あり1環境と16環境の軌跡は数値差が出る場合がある。学習中の平均値は今回の決定論的評価と同じではない。\nモデル・設定・学習時ソース・最終重み・元データ・TensorBoard・グラフを保存。別PCでの単独実行は未確認。USDに元ワークスペースへの参照が残る場合がある。\n')
(OUT/'report.html').write_text(f'<!doctype html><meta charset="utf-8"><title>v29 歩行確認</title><body style="max-width:1100px;margin:30px auto;font-family:sans-serif"><h1>v29 歩行確認</h1><p>4姿勢×4条件、計16ケース中{len(survived)}ケースが120秒上限に到達。v27は同じ試験で11ケース。</p><p><a href="summary.json">比較と数値</a> / <a href="README.txt">測定条件</a> / <a href="replay.sh">GUI再生</a></p><h2>前進・歩数・横ずれ・高さ</h2><img style="width:100%" src="evaluation/screening_120s.png"><h2>学習曲線</h2><img style="width:100%" src="training/learning_curves.png"><p><a href="evaluation/trajectories.csv">計測CSV</a></p></body>')
manifest={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256.json'};(OUT/'SHA256.json').write_text(json.dumps(manifest,indent=2))
with tarfile.open(OUT.with_suffix('.tar.gz'),'w:gz') as tar:tar.add(OUT,arcname=OUT.name)
assert all(hashlib.sha256((OUT/k).read_bytes()).hexdigest()==v for k,v in manifest.items())
print('V28 RECORD SAVED AND VERIFIED',OUT);print(json.dumps(summary,indent=2))
