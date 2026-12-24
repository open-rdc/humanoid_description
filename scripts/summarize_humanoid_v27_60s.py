from pathlib import Path
import csv,json,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];p=ROOT/'logs/diagnostics/v27_long_60s';r=json.loads((p/'report.json').read_text());rows=list(csv.DictReader((p/'trajectories.csv').open()));fig,axes=plt.subplots(4,1,figsize=(11,12),sharex=True)
for c in r['cases']:
 a=[x for x in rows if int(x['state_index'])==c['state_index']];v=lambda k:np.array([float(x[k]) for x in a]);t=v('time_s')
 c.update(lateral_end_m=float(v('lateral_distance_m')[-1]),max_abs_lateral_m=float(abs(v('lateral_distance_m')).max()),heading_end_deg=float(v('heading_error_deg')[-1]))
 for start,end in ((0,20),(20,40),(40,60)):
  mask=(t>=max(start,1/60))&(t<=end);inds=np.flatnonzero(mask)
  if len(inds)>1:
   c[f'interval_{start}_{end}']={'duration_s':float(t[inds[-1]]-t[inds[0]]),'forward_delta_m':float(v('forward_distance_m')[inds[-1]]-v('forward_distance_m')[inds[0]]),'loaded_steps_delta':float(v('continue_count')[inds[-1]]-v('continue_count')[inds[0]])}
 for ax,key in zip(axes,('forward_distance_m','continue_count','lateral_distance_m','heading_error_deg')):ax.plot(t,v(key),label=str(c['state_index']),linewidth=1)
for ax,label in zip(axes,('Forward +X (m)','Loaded alternating steps','Lateral displacement (m)','Heading error (deg)')):
 ax.set_ylabel(label);ax.grid(alpha=.25);ax.axvline(20,color='gray',linestyle='--');ax.axvline(30,color='gray',linestyle=':')
axes[0].legend(title='Original start',ncol=8,fontsize=7);axes[-1].set_xlabel('Time (s)');fig.suptitle('v27 unchanged actor: 60s diagnostic, 16 original starts');fig.tight_layout();fig.savefig(p/'continuation_60s.png',dpi=150);fig.savefig(p/'continuation_60s.pdf')
r['summary'].update(median_final_forward_m=float(np.median([c['forward_m'] for c in r['cases']])),median_abs_lateral_end_m=float(np.median([abs(c['lateral_end_m']) for c in r['cases']])))
(p/'report.json').write_text(json.dumps(r,indent=2));out=ROOT/'records/v27_60s_20261128';shutil.copytree(p,out,dirs_exist_ok=True)
for n in ('evaluate_humanoid_v27_60s.py','summarize_humanoid_v27_60s.py'):shutil.copy2(ROOT/'scripts'/n,out/n)
print(json.dumps(r['summary'],indent=2));print('Cases',[(c['state_index'],round(c['duration_s'],2),round(c['forward_m'],2),round(c['lateral_end_m'],2),c['failure_reasons']) for c in r['cases']])
