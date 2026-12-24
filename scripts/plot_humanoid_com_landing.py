"""Static evidence plot for deterministic COM/landing diagnostics."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];folder=ROOT/'logs/diagnostics/v19_com_landing'
r=json.loads((folder/'report.json').read_text());fig,axes=plt.subplots(2,2,figsize=(11,7),sharex='col')
for col,side in enumerate((0,1)):
 e=next(x for x in r['episodes'] if x['initial_goal_side']==side and x['first_touchdown_index'] is not None)
 rows=e['samples'];t=np.arange(1,len(rows)+1)/60;touch=(e['first_touchdown_index']+1)/60
 vals=lambda k:np.array([x[k] for x in rows])
 ax=axes[0,col];ax.fill_between(t,100*vals(f'foot/{side}/back_x_m'),100*vals(f'foot/{side}/front_x_m'),color='#4f8cc9',alpha=.25,label='Receiving sole outline')
 ax.plot(t,100*vals('com_x_m'),color='#222222',label='Whole-body COM')
 ax.plot(t,100*vals('diagnostic_capture_x_m'),'--',color='#d27b22',label='COM + forward momentum estimate')
 ax.axvline(touch,color='#777777',linestyle=':',label='First touchdown')
 ax.set_title(('Left' if side==0 else 'Right')+' first swing, state '+str(e['state_index']));ax.set_ylabel('Forward position (cm, +X)');ax.grid(alpha=.2)
 ax=axes[1,col];ax.plot(t,vals('com_vx_m_s'),color='#222222',label='COM forward velocity')
 ax.axhline(0,color='#999999',linewidth=.8);ax.axhline(.05,color='#34936b',linestyle='--',label='Command: +0.05 m/s');ax.axvline(touch,color='#777777',linestyle=':')
 ax.set_ylabel('Forward velocity (m/s)');ax.set_xlabel('Time from reset (s)');ax.grid(alpha=.2)
axes[0,0].legend(fontsize=8);axes[1,0].legend(fontsize=8)
fig.suptitle('v19: foot moves ahead while COM remains behind (no retraining)',fontsize=13)
fig.text(.5,.01,'Projected sole outline is not the measured contact patch. Momentum estimate is sagittal only.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.035,1,.95));fig.savefig(folder/'com_landing.png',dpi=160)
print(folder/'com_landing.png')
