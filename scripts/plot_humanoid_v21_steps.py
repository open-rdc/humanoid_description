from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]/'logs/diagnostics/v21_steps'
r=json.loads((root/'report.json').read_text());e=next(e for e in r['episodes'] if e['state_index']==r['summary']['best_state']);rows=e['samples'];t=np.arange(1,len(rows)+1)/60
v=lambda k:np.array([x[k] for x in rows])
fig,ax=plt.subplots(3,1,figsize=(10,8),sharex=True)
for side,color in ((0,'#337ab7'),(1,'#d48223')):
 x=v(f'step_foot_{side}_x_m');ax[0].plot(t,100*(x-x[0]),color=color,label=('Left' if side==0 else 'Right')+' foot')
 ax[1].plot(t,100*v(f'foot/{side}/exact_sole_height_m'),color=color)
 ax[2].plot(t,v(f'foot/{side}/normal_force_z_n'),color=color)
body=v('step_body_x_m');ax[0].plot(t,100*(body-body[0]),color='#222222',label='Torso')
for event in e['touchdowns']:
 if event['qualified_forward_step']:
  for a in ax:a.axvline(event['time_s'],color='#2a9755',linestyle='--')
ax[1].axhline(.8,color='#777777',linestyle=':',label='8 mm clearance')
ax[0].set_ylabel('Forward displacement (cm)');ax[1].set_ylabel('Sole clearance (cm)');ax[2].set_ylabel('Normal force (N)');ax[2].set_xlabel('Time from reset (s)')
ax[0].legend(loc='upper left');ax[1].legend(loc='upper left')
for a in ax:a.grid(alpha=.2)
fig.suptitle('v21, initial state '+str(e['state_index'])+': measured forward step at 0.83 s (green line)',fontsize=12)
fig.text(.5,.01,'Displacements are relative to each initial position. Later forward motion includes sliding/unstable steps.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.03,1,.96));fig.savefig(root/'selected_steps.png',dpi=150)
reference={'checkpoint':'logs/rsl_rl/humanoid_6dof_g1_walk_v21_loadshift_plusx/2026-11-25_06-40-41_039382/model_1499.pt','bank':'experiments/g1_walk_v21_loadshift_plusx/landing_states.json','best_state_index':e['state_index'],'events':[x for x in e['touchdowns'] if x['qualified_forward_step']],'notes':'Preserve this learned policy as a stepping candidate. Loadshift success zero does not imply zero incidental steps. One kinematically qualified forward touchdown is not proof of stable load transfer or continuous alternating walking.'}
(root/'promising_policy_reference.json').write_text(json.dumps(reference,indent=2))
print(root/'selected_steps.png')
