"""Plot endpoint support evidence separately from failed transfer trials."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];out=ROOT/'logs/diagnostics/quasistatic_support'
r=json.loads((out/'endpoint_report.json').read_text());fig,axes=plt.subplots(3,2,figsize=(11,9),sharex='col')
for side in (0,1):
 for bias in (False,True):
  c=next(x for x in r['cases'] if x['side']==side and x['feedforward']==bias);rows=c['samples'];t=np.array([x['time_s'] for x in rows]);color='#22855d' if bias else '#b46933';label='Motor gravity feedforward' if bias else 'PD only'
  load=np.array([x[f'foot/{side}/normal_force_z_n']/max(1,sum(x[f'foot/{j}/normal_force_z_n'] for j in (0,1))) for x in rows])
  axes[0,side].plot(t,load,color=color,label=label)
  name=['left_hip_motor_joint2','right_hip_motor_joint2'][side]
  axes[1,side].plot(t,np.rad2deg([x[f'joint/{name}/position_rad'] for x in rows]),color=color,label=label)
  axes[2,side].plot(t,[x[f'joint/{name}/torque_nm'] for x in rows],color=color,label=label)
  if bias:
   good=np.array([x['qualified_support'] for x in rows]);axes[0,side].fill_between(t,0,1,where=good,color=color,alpha=.12,label='Qualified near-ground support')
   axes[1,side].plot(t,np.rad2deg([x[f'joint/{name}/target_rad'] for x in rows]),'--',color='#555555',label='Angle target')
 axes[0,side].axhline(.85,color='#777777',linestyle=':');axes[0,side].set_ylim(0,1.05);axes[0,side].set_title(('Left' if side==0 else 'Right')+' support: hold '+str(round(next(x['best_support_hold_s'] for x in r['cases'] if x['side']==side and x['feedforward']),2))+' s')
 axes[0,side].set_ylabel('Support-foot load share');axes[1,side].set_ylabel('Support hip roll (deg)');axes[2,side].set_ylabel('Support hip torque (Nm)');axes[2,side].axhline(7.5,color='#777777',linestyle=':');axes[2,side].axhline(-7.5,color='#777777',linestyle=':');axes[2,side].set_xlabel('Time after endpoint initialization (s)')
 for row in range(3):axes[row,side].grid(alpha=.2)
axes[0,0].legend(fontsize=8);axes[1,0].legend(fontsize=8)
fig.suptitle('Support pose can be held with motor feedforward; reaching it is not yet demonstrated',fontsize=12)
fig.tight_layout(rect=(0,0,1,.96));fig.savefig(out/'endpoint_support.png',dpi=150);print(out/'endpoint_support.png')
