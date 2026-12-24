"""Assemble the measured v26 walking evidence and exact saved model/config."""
from pathlib import Path
import json,shutil,csv,hashlib,tarfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'records/v26_walk_20261127';OUT.mkdir(parents=True,exist_ok=True)
for d in ('evaluation','video','training','source','model'): (OUT/d).mkdir(exist_ok=True)
RUN=ROOT/'logs/rsl_rl/humanoid_6dof_g1_walk_v26_straight_plusx/2026-11-27_06-36-57_717533'
for p in RUN.iterdir():
 if p.is_file() and (p.suffix in ('.py','.json') or p.name=='model_1499.pt' or p.name.startswith('events.out')):shutil.copy2(p,OUT/('source' if p.suffix=='.py' else 'training')/p.name)
shutil.copytree(ROOT/'models/humanoid_joint24_roll_m40_knee_m10_70_20261122',OUT/'model/snapshot',dirs_exist_ok=True)
for p in (ROOT/'records/v26_forward_check_20261127').iterdir():
 if p.is_file():shutil.copy2(p,OUT/'evaluation'/p.name)
for p in (ROOT/'logs/diagnostics/v26_tracking').iterdir():
 if p.is_file():shutil.copy2(p,OUT/'video'/p.name)
shutil.copy2('/tmp/humanoid_g1_walk_v26_straight_training.log',OUT/'training/training.log')
for n in ('evaluate_humanoid_v26_long.py','record_humanoid_v26_tracking.py','summarize_humanoid_v26_forward.py','save_humanoid_v26_record.py','play_humanoid_6dof.py'):shutil.copy2(ROOT/'scripts'/n,OUT/'source'/n)
ea=EventAccumulator(str(RUN),size_guidance={'scalars':0});ea.Reload()
with (OUT/'training/scalars.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['tag','iteration','wall_time','value'])
 for tag in ea.Tags()['scalars']:
  for e in ea.Scalars(tag):w.writerow([tag,e.step,e.wall_time,e.value])
fig,axes=plt.subplots(2,2,figsize=(11,8))
for ax,tag,label,factor in zip(axes.flat,['Train/mean_reward','Train/mean_episode_length','Straight/forward_velocity_m_s','Straight/abs_lateral_velocity_m_s'],['Mean training reward','Mean episode duration (s)','Mean forward velocity (m/s)','Mean absolute lateral velocity (m/s)'],[1,1/60,1,1]):
 es=ea.Scalars(tag);x=np.array([e.step for e in es]);y=np.array([e.value for e in es])*factor;ax.plot(x,y,alpha=.25)
 if len(y)>=50:ax.plot(x[49:],np.convolve(y,np.ones(50)/50,'valid'))
 for switch in (500,1000):ax.axvline(switch,color='gray',linestyle='--',alpha=.5)
 ax.set_title(label);ax.set_xlabel('Learning iteration');ax.grid(alpha=.25)
fig.suptitle('v26 training: 8s -> 12s -> 20s; raw and 50-update means');fig.tight_layout();fig.savefig(OUT/'training/learning_curves.png',dpi=150);fig.savefig(OUT/'training/learning_curves.pdf');plt.close(fig)
measurement=json.loads((OUT/'evaluation/forward_diagnosis.json').read_text());video=json.loads((OUT/'video/metadata.json').read_text());measurement['separate_single_env_video']=video['result'];(OUT/'summary.json').write_text(json.dumps(measurement,indent=2))
(OUT/'README.txt').write_text('v26 歩行確認・保存記録 2026-11-27\n最終モデルmodel_1499.pt。1500更新。外部支持なし、6モーターで制御。\n16接地初期姿勢から各1回、30秒上限(実測29.983秒)の決定論的検証。14例は時間制限に到達。2例は高さ低下(17.217秒)と膝接触(6.25秒)で終了。全16例の終了時前進距離中央値3.828m、横ずれ絶対値中央値0.369m。生存14例の平均前進速度約0.122〜0.135m/s。\n横ずれは途中で+Yから-Yへ変化し、直進性は未完成。歩数は荷重・足の浮き・交互着地条件を満たすイベント数であり、人が映像で数える歩数と同じとは限らない。\n別途、初期姿勢3を単一環境で録画。video/metadata.jsonとsummary.jsonに結果を記録。動画は実速度。バッチ数・描画条件による物理演算の差があるため、16環境の同じ初期番号と完全一致する保証はない。\nこの16例は固定試験セットであり、任意の姿勢や外乱に対する成功率ではない。現在のGUIは20秒でリセットし、本検証は30秒に延長した。\n学習グラフ・TensorBoardイベント・CSV・生ログ・学習時ソース・最終重み・モデルスナップショットを保存。モデルの参照先には元ワークスペース依存があり、他PCでの単独実行は未確認。\n')
cmd=f'cd {ROOT}\nenv -u XAUTHORITY DISPLAY=:1 /isaac-sim/python.sh scripts/play_humanoid_6dof.py --task g1 --num_envs 1 --device cuda:0 --checkpoint {RUN.relative_to(ROOT)}/model_1499.pt --play_debug --kit_args=--/renderer/multiGpu/enabled=false\n';(OUT/'replay.sh').write_text('#!/usr/bin/env bash\nset -e\n'+cmd)
(OUT/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>v26 歩行確認</title><body style="max-width:1100px;margin:30px auto;font-family:sans-serif"><h1>v26 歩行確認</h1><p>外部支持なし。16初期姿勢中14例が30秒上限に到達。前進距離中央値3.83m。生存例の平均速度約0.12〜0.14m/s。横ずれ中央値約37cm、直進性は引き続き改善対象。</p><h2>初期姿勢3・単一環境の実速度動画</h2><video controls style="width:100%" src="video/tracking_side_view.mp4"></video><p>16環境の計測とは別の録画。結果は<a href="summary.json">summary.json</a>。</p><h2>16初期姿勢の計測</h2><img style="width:100%" src="evaluation/forward_diagnosis.png"><h2>学習曲線</h2><img style="width:100%" src="training/learning_curves.png"><p><a href="README.txt">条件・限界</a> / <a href="evaluation/trajectories.csv">計測CSV</a> / <a href="replay.sh">再生コマンド</a></p></body>')
manifest={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256.json'};(OUT/'SHA256.json').write_text(json.dumps(manifest,indent=2))
archive=OUT.with_suffix('.tar.gz')
with tarfile.open(archive,'w:gz') as tar:tar.add(OUT,arcname=OUT.name)
assert all(hashlib.sha256((OUT/k).read_bytes()).hexdigest()==v for k,v in manifest.items())
with tarfile.open(archive) as tar:assert any(n.endswith('model_1499.pt') for n in tar.getnames())
print('V26 RECORD SAVED AND VERIFIED',OUT,'video:',video['result'],flush=True)
