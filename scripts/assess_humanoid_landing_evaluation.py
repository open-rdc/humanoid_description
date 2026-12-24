"""Summarize completed landing-task episodes, split by requested swing side."""
import json,sys,statistics
from pathlib import Path
path=Path(sys.argv[1]);samples=json.loads(path.read_text())['samples'];episodes=[]
for r in samples:
 if not episodes or r['episode_step']<=episodes[-1][-1]['episode_step']:episodes.append([])
 episodes[-1].append(r)
rows=[]
for i,ep in enumerate(episodes):
 goal=int(ep[0]['landing_goal_side']);last=ep[-1];success=any(r['landing_success_event'] for r in ep)
 reasons=[k for k in ('height_fail','tilt_fail','knee_fail','drift_fail') if last[k]]
 safe_air=[r for r in ep if r['height_m']>.26 and r['tilt_deg']<25 and r[f'foot/{1-goal}/contact'] and not r[f'foot/{goal}/contact']]
 rows.append(dict(episode=i,goal=goal,complete=bool(success or reasons or last['timeout']),success=success,physical_failure=bool(reasons),failure_reasons=reasons,duration_s=len(ep)/60,peak_safe_clearance_m=max((r[f'foot/{goal}/exact_sole_height_m'] for r in safe_air),default=0),qualified_air_s=sum(bool(r.get('qualified_goal_air')) for r in ep)/60,forward_m=last['forward_distance_m']))
summary={'seconds':len(samples)/60,'completed':sum(r['complete'] for r in rows),'successes':sum(r['success'] for r in rows),'scope':'Noise-free replay from recorded first-landing states, with resets; not continuous walking.','by_goal':[]}
for side in (0,1):
 sub=[r for r in rows if r['goal']==side and r['complete']]
 summary['by_goal'].append({'goal_side':side,'completed':len(sub),'successes':sum(r['success'] for r in sub),'physical_failures':sum(r['physical_failure'] for r in sub),'mean_duration_s':statistics.mean(r['duration_s'] for r in sub) if sub else None,'mean_peak_safe_clearance_m':statistics.mean(r['peak_safe_clearance_m'] for r in sub) if sub else None,'max_safe_clearance_m':max((r['peak_safe_clearance_m'] for r in sub),default=0)})
path.with_name('assessment.json').write_text(json.dumps({'summary':summary,'episodes':rows},indent=2));print(json.dumps(summary,indent=2))
