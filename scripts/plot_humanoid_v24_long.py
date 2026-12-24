from pathlib import Path
import json,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];p=ROOT/'logs/diagnostics/v24_long_30s'
r=json.loads((p/'report.json').read_text());rows=list(csv.DictReader((p/'trajectories.csv').open()));fig,axes=plt.subplots(3,1,figsize=(11,11),sharex=True)
for c in r['cases']:
 s=c['state_index'];a=[x for x in rows if int(x['state_index'])==s];t=[float(x['time_s']) for x in a]
 for ax,key in zip(axes,['forward_distance_m','continue_count','height_m']):ax.plot(t,[float(x[key]) for x in a],label=str(s),linewidth=1)
for ax,label in zip(axes,['Forward (+X), m','Loaded alternating steps','Root height (m)']):ax.set_ylabel(label);ax.axvline(6,color='black',linestyle='--',alpha=.5);ax.grid(alpha=.25)
axes[0].legend(title='Initial state',ncol=8,fontsize=7);axes[-1].set_xlabel('Time (s)');fig.suptitle('Saved v24 policy: 30s limit, 16 grounded starts, no external support\nDashed line: original 6s training horizon');fig.tight_layout();fig.savefig(p/'long_walk.png',dpi=150);fig.savefig(p/'long_walk.pdf');print(json.dumps(r,indent=2))
