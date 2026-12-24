from pathlib import Path
import json,csv,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];p=ROOT/'logs/diagnostics/v27_robust_120s';r=json.loads((p/'report.json').read_text());rows=list(csv.DictReader((p/'trajectories.csv').open()));summary={};fig,axes=plt.subplots(4,1,figsize=(11,13),sharex=True)
colors=['tab:blue','tab:orange','tab:green','tab:red']
for c in r['cases']:
 a=[x for x in rows if int(x['case_id'])==c['case_id']];v=lambda k:np.array([float(x[k]) for x in a]);t=v('time_s')
 c.update(lateral_end_m=float(v('lateral_distance_m')[-1]),max_abs_lateral_m=float(abs(v('lateral_distance_m')).max()))
 for ax,key in zip(axes,('forward_distance_m','continue_count','lateral_distance_m','height_m')):ax.plot(t,v(key),color=colors[c['case_id']//4],alpha=.7,label=c['condition'] if c['case_id']%4==0 else None)
for condition in ('nominal','yaw_1deg','friction_10pct','yaw_and_friction'):
 cases=[c for c in r['cases'] if c['condition']==condition];summary[condition]={'cases':len(cases),'reached_120s':sum(c['reached_120s'] for c in cases),'median_duration_s':float(np.median([c['duration_s'] for c in cases])),'median_final_forward_m':float(np.median([c['forward_m'] for c in cases])),'median_abs_lateral_end_m':float(np.median([abs(c['lateral_end_m']) for c in cases]))}
r['condition_summary']=summary;r['scope']='Fixed screening of4 original grounded starts [0,3,5,15] x4 conditions. Initial yaw +/-1degree preserves sole height; robot material friction multiplied by0.9/1.1 with ground unchanged, effective combined friction change is smaller. No external support,no learning. Not a statistical success probability. Legacy continue_completed_6s snapshot means current120s horizon here.'
for ax,label in zip(axes,('Forward +X (m)','Loaded alternating steps','Lateral offset (m)','Root height (m)')):ax.set_ylabel(label);ax.grid(alpha=.25);ax.axvline(60,color='gray',linestyle='--')
axes[0].legend();axes[-1].set_xlabel('Time (s)');fig.suptitle('v27 unchanged actor:120s screening,4 starts x4 conditions');fig.tight_layout();fig.savefig(p/'screening_120s.png',dpi=150);fig.savefig(p/'screening_120s.pdf');(p/'report.json').write_text(json.dumps(r,indent=2))
# Inspect the previous46s failure without changing its reset threshold.
prior=list(csv.DictReader((ROOT/'records/v27_60s_20261128/trajectories.csv').open()));prior=[x for x in prior if int(x['state_index'])==5 and float(x['time_s'])>=43];t=np.array([float(x['time_s']) for x in prior]);fig,ax=plt.subplots(3,1,figsize=(10,8),sharex=True)
ax[0].plot(t,[float(x['height_m']) for x in prior]);ax[0].set_ylabel('Root height(m)');ax[1].plot(t,[float(x['tilt_deg']) for x in prior]);ax[1].set_ylabel('Tilt(deg)')
for i in (0,1):ax[2].plot(t,[float(x[f'foot/{i}/normal_force_z_n']) for x in prior],label=str(i))
ax[2].set_ylabel('Normal force(N)');ax[2].set_xlabel('Time(s)');ax[2].legend()
for a in ax:a.grid(alpha=.25)
fig.suptitle('Previous v27 start5:rapid loss of posture before height termination');fig.tight_layout();fig.savefig(p/'previous_failure.png',dpi=150)
out=ROOT/'records/v27_robust_120s_20261128';shutil.copytree(p,out,dirs_exist_ok=True)
for n in ('evaluate_humanoid_v27_robust_120s.py','summarize_humanoid_v27_robust_120s.py','humanoid_robust_walk_task.py'):shutil.copy2(ROOT/'scripts'/n,out/n)
print(json.dumps(summary,indent=2));print('Cases',[(c['case_id'],c['condition'],c['state_index'],round(c['duration_s'],2),round(c['forward_m'],2),c['failure_reasons']) for c in r['cases']])
