from pathlib import Path
import csv,json,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];p=ROOT/'logs/diagnostics/v26_long_30s';rows=list(csv.DictReader((p/'trajectories.csv').open()));report=json.loads((p/'report.json').read_text());details=[]
fig,axes=plt.subplots(4,1,figsize=(11,13),sharex=True)
for case in report['cases']:
 i=case['state_index'];a=[x for x in rows if int(x['state_index'])==i];t=np.array([float(x['time_s']) for x in a]);v=lambda k:np.array([float(x[k]) for x in a])
 events=t[v('twostep_loaded_event')>0];x=v('forward_distance_m');y=v('lateral_distance_m')
 d={**case,'last_loaded_step_s':float(events[-1]) if len(events) else None,'peak_forward_m':float(x.max()),'lateral_end_m':float(y[-1]),'max_abs_lateral_m':float(abs(y).max()),'heading_end_deg':float(v('heading_error_deg')[-1])}
 for start,end in ((0,6),(6,12),(12,20),(20,30)):
  mask=(t>=max(start,1/60))&(t<=end)
  if mask.any():
   z=np.flatnonzero(mask);d[f'interval_{start}_{end}']={'observed_s':float(t[z[-1]]-t[z[0]]),'forward_delta_m':float(x[z[-1]]-x[z[0]]),'loaded_steps_delta':float(v('continue_count')[z[-1]]-v('continue_count')[z[0]])}
 details.append(d)
 for ax,key in zip(axes,('forward_distance_m','continue_count','lateral_distance_m','height_m')):ax.plot(t,v(key),label=str(i),linewidth=1)
for ax,label in zip(axes,('Forward (+X), m','Loaded alternating steps','Lateral displacement, m','Root height, m')):
 ax.set_ylabel(label);ax.grid(alpha=.25);ax.axvline(20,color='black',linestyle='--',alpha=.4)
axes[0].legend(title='Original start index',ncol=8,fontsize=7);axes[-1].set_xlabel('Time (s)');fig.suptitle('v26 final actor: 16 original starts; 30s diagnostic limit\nDashed: 20s final training horizon. Curves stop at first physical failure/timeout.');fig.tight_layout();fig.savefig(p/'forward_diagnosis.png',dpi=150);fig.savefig(p/'forward_diagnosis.pdf')
baseline=json.loads((ROOT/'records/v24_long_30s_20261127/report.json').read_text())
summary={'scope':'One deterministic rollout per original start; no learning or external support. v24 reference uses same 16-start 30s setup.','v24':baseline['summary'],'v26':report['summary'],'v26_median_final_forward_m':float(np.median([d['forward_m'] for d in details])),'v26_median_peak_forward_m':float(np.median([d['peak_forward_m'] for d in details])),'v26_median_abs_lateral_end_m':float(np.median([abs(d['lateral_end_m']) for d in details])),'v26_cases':details}
(p/'forward_diagnosis.json').write_text(json.dumps(summary,indent=2));out=ROOT/'records/v26_forward_check_20261127';shutil.copytree(p,out,dirs_exist_ok=True)
for n in ('evaluate_humanoid_v26_long.py','summarize_humanoid_v26_forward.py'):shutil.copy2(ROOT/'scripts'/n,out/n)
print(json.dumps({k:v for k,v in summary.items() if k!='v26_cases'},indent=2));print('Cases:',[(d['state_index'],round(d['duration_s'],2),round(d['forward_m'],2),round(d['lateral_end_m'],2),d['loaded_steps'],d['last_loaded_step_s']) for d in details])
