"""Save v27's fixed 16-start60s evaluation, training curves and exact checkpoint."""
from pathlib import Path
import json,csv,shutil,hashlib,tarfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'records/v27_walk_20261128';OUT.mkdir(parents=True,exist_ok=True)
RUN=ROOT/'logs/rsl_rl/humanoid_6dof_g1_walk_v27_line_plusx/2026-11-27_14-46-29_338556';EVAL=ROOT/'records/v27_60s_20261128'
for name in ('evaluation','training','source','model'):(OUT/name).mkdir(exist_ok=True)
for p in RUN.iterdir():
 if p.is_file() and (p.suffix in ('.py','.json','.txt','.sh') or p.name=='model_1499.pt' or p.name.startswith('events.out')):shutil.copy2(p,OUT/('source' if p.suffix=='.py' else 'training')/p.name)
for p in EVAL.iterdir():
 if p.is_file():shutil.copy2(p,OUT/'evaluation'/p.name)
shutil.copytree(ROOT/'models/humanoid_joint24_roll_m40_knee_m10_70_20261122',OUT/'model/snapshot',dirs_exist_ok=True)
shutil.copy2('/tmp/humanoid_g1_walk_v27_line_training.log',OUT/'training/training.log')
for n in ('save_humanoid_v27_record.py','evaluate_humanoid_v27_60s.py','summarize_humanoid_v27_60s.py','play_humanoid_6dof.py'):shutil.copy2(ROOT/'scripts'/n,OUT/'source'/n)
r=json.loads((EVAL/'report.json').read_text());baseline=json.loads((ROOT/'records/v26_60s_20261127/report.json').read_text());rows=list(csv.DictReader((EVAL/'trajectories.csv').open()));cases=r['cases'];survived=[c for c in cases if c['reached_60s']]
summary={'scope':'One deterministic rollout for each of16 original grounded starts,60s limit,seed42,no external support,no learning. This fixed test set is not a statistical robustness probability.','v26':baseline['summary'],'v27':r['summary'],'v27_survivor_median_forward_m':float(np.median([c['forward_m'] for c in survived])) if survived else None,'v27_survivor_median_speed_m_s':float(np.median([c['forward_m']/c['duration_s'] for c in survived])) if survived else None,'failure_cases':[c for c in cases if not c['reached_60s']]}
intervals=[]
for lo,hi in ((0,20),(20,40),(40,60)):
 a=[x for x in rows if lo<=float(x['time_s'])<hi];slips=[]
 for row in a:
  for side in (0,1):
   if float(row[f'foot/{side}/normal_force_z_n'])>10:slips.append(float(row[f'foot/{side}/slip_m_s']))
 intervals.append({'start_s':lo,'end_s':hi,'mean_loaded_contact_slip_m_s':float(np.mean(slips)) if slips else None,'note':'Only available active-case samples; later intervals exclude early failures.'})
summary['contact_diagnostics']=intervals;(OUT/'summary.json').write_text(json.dumps(summary,indent=2))
ea=EventAccumulator(str(RUN),size_guidance={'scalars':0});ea.Reload()
with (OUT/'training/scalars.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['tag','iteration','wall_time','value'])
 for tag in ea.Tags()['scalars']:
  for e in ea.Scalars(tag):w.writerow([tag,e.step,e.wall_time,e.value])
fig,axes=plt.subplots(2,2,figsize=(11,8))
for ax,tag,label,factor in zip(axes.flat,['Train/mean_episode_length','Straight/forward_velocity_m_s','Line/abs_offset_m','Line/abs_heading_deg'],['Mean training episode duration (s)','Mean forward velocity (m/s)','Mean absolute line offset (m)','Mean absolute heading error (deg)'],[1/60,1,1,1]):
 es=ea.Scalars(tag);x=np.array([e.step for e in es]);y=np.array([e.value for e in es])*factor;ax.plot(x,y,alpha=.25)
 if len(y)>=50:ax.plot(x[49:],np.convolve(y,np.ones(50)/50,'valid'))
 for switch in (500,1000):ax.axvline(switch,color='gray',linestyle='--')
 ax.set_title(label);ax.set_xlabel('Learning iteration');ax.grid(alpha=.25)
fig.suptitle('v27:20s ->40s ->60s curriculum; raw and50-update means');fig.tight_layout();fig.savefig(OUT/'training/learning_curves.png',dpi=150);fig.savefig(OUT/'training/learning_curves.pdf');plt.close(fig)
(OUT/'replay.sh').write_text(f'#!/usr/bin/env bash\nset -e\ncd {ROOT}\nenv -u XAUTHORITY DISPLAY=:1 /isaac-sim/python.sh scripts/play_humanoid_6dof.py --task g1 --num_envs 1 --device cuda:0 --checkpoint {RUN.relative_to(ROOT)}/model_1499.pt --play_debug --kit_args=--/renderer/multiGpu/enabled=false\n')
text=f'''v27 歩行確認 2026-11-28\n1500更新完了。6モーター、外部支持なし。16種類の接地初期姿勢から各1回、上限60秒(通常タイムアウト59.983秒)で評価。\n60秒到達 {r['summary']['reached_60s']}/16。v26は0/16。\n詳細はsummary.json、evaluation/report.json、CSV、グラフに保存。速度・横ずれは初期の進行方向に対する値。エピソード終了までの継続時間は歩行時間と同義ではないため、歩数・前進の時系列も参照。歩数は荷重を確認した交互着地イベントであり、人が映像で数える歩数とは同じでない。\n固定16例の結果であり任意の初期姿勢・外乱に対する成功率ではない。描画あり単一環境の軌跡は16環境バッチと数値差が出る場合がある。\n学習・評価の元データ、最終重み、設定、ソース、モデルスナップショットとSHA256を保存。他PCでの単独動作は未確認、USDには元ワークスペースへの参照がある場合がある。\n''';(OUT/'README.txt').write_text(text)
(OUT/'report.html').write_text(f'<!doctype html><meta charset="utf-8"><title>v27 歩行確認</title><body style="max-width:1100px;margin:30px auto;font-family:sans-serif"><h1>v27 歩行確認</h1><p>16初期姿勢中{r["summary"]["reached_60s"]}例が60秒上限まで継続。外部支持なし。v26は同条件で0例。</p><p><a href="summary.json">結果と比較</a> / <a href="README.txt">条件・限界</a> / <a href="replay.sh">再生コマンド</a></p><h2>60秒の前進・歩数・横ずれ・向き</h2><img style="width:100%" src="evaluation/continuation_60s.png"><h2>学習曲線</h2><img style="width:100%" src="training/learning_curves.png"><p><a href="evaluation/trajectories.csv">計測CSV</a> / <a href="training/scalars.csv">学習CSV</a></p></body>')
manifest={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256.json'};(OUT/'SHA256.json').write_text(json.dumps(manifest,indent=2))
with tarfile.open(OUT.with_suffix('.tar.gz'),'w:gz') as tar:tar.add(OUT,arcname=OUT.name)
assert all(hashlib.sha256((OUT/k).read_bytes()).hexdigest()==v for k,v in manifest.items())
print('V27 RECORD SAVED AND VERIFIED',OUT);print(json.dumps(summary,indent=2))
