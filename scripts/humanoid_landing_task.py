"""Separate second-step task using real first-landing states; unchanged mechanics."""
from pathlib import Path
import json,math
import torch
from humanoid_g1_rewards import g1_walking_terms, WEIGHTS as BASE_WEIGHTS
from humanoid_g1_progress_rewards import normalized_velocity_tracking

SETTINGS={'episode_length_s':2.,'goal_clearance_m':.01,'min_air_s':.05,'min_forward_m':.01,'min_lead_m':.005,'landing_hold_s':.05,
          'success_bonus':2.,'touchdown_bonus':.3,'liftoff_bonus':.1,'failure_cost':1.,'timeout_cost':.5}
WEIGHTS={k:v for k,v in BASE_WEIGHTS.items() if k in ('base_linear_velocity','base_angular_velocity','joint_vel','joint_acc','dof_pos_limits','energy','base_height','undesired_contacts')}
WEIGHTS.update(goal_lift=.6,goal_forward_swing=.8,track_lin_vel_xy=.5,forward_progress=1.,action_rate=.02,flat_orientation=2.,joint_deviation_legs=.1,feet_slide=1.,long_goal_air=1.,time_cost=.1)
EVENT_WEIGHTS={k:SETTINGS[k] for k in ('success_bonus','touchdown_bonus','liftoff_bonus','failure_cost','timeout_cost')}

def validate_bank(bank):
 states=bank.get('states',[])
 if not states or set(s['goal_swing_side'] for s in states)!={0,1}:raise ValueError('Landing bank must contain both goal sides')
 grounded=bank.get('kind')=='grounded_prepared_start'
 n=len(bank['joint_names'])
 for s in states:
  for name,length in [('root_state',13),('joint_pos',n),('joint_vel',n),('joint_targets',6),('actions',6),('raw_actions',6),('previous_actions',6),('previous_raw_actions',6)]:
   value=torch.tensor(s[name])
   if value.numel()!=length or not torch.isfinite(value).all():raise ValueError('Invalid landing state '+name)
  if abs(torch.linalg.vector_norm(torch.tensor(s['root_state'][3:7],dtype=torch.float32)).item()-1)>1e-3:raise ValueError('Invalid root quaternion')
  if grounded:
   root=torch.tensor(s['root_state'],dtype=torch.float32)
   if not s.get('support_released') or len(s['foot_contact'])!=2 or not all(s['foot_contact']):raise ValueError('Grounded start must have released support and two contacts')
   if len(s.get('normal_forces_n',[]))!=2 or not all(x>5 for x in s['normal_forces_n']):raise ValueError('Grounded feet must carry load')
   if root[7:10].norm()>=.05 or root[10:13].norm()>=.3:raise ValueError('Grounded start still moving too fast')
  elif s['landed_side'] not in (0,1) or s['goal_swing_side']!=1-s['landed_side'] or len(s['foot_contact'])!=2 or not all(s['foot_contact']):raise ValueError('Goal must be opposite the recorded landing')
  if any(abs(x)>1.00001 for name in ('actions','raw_actions','previous_actions','previous_raw_actions') for x in s[name]):raise ValueError('Landing actions outside [-1,1]')
  if not 0<=s['gait_phase']<1:raise ValueError('Invalid gait phase')
 return bank


def landing_event_step(contact,goal,sole_height,air_time,touchdown_air,advance,lead,safe,peak,pending,hold,success,dt):
 index=goal[:,None];own=contact.gather(1,index)[:,0];other=contact.gather(1,1-index)[:,0]
 h=sole_height.gather(1,index)[:,0];peak=torch.where(~own,torch.maximum(peak,h),peak)
 td=(touchdown_air.gather(1,index)[:,0]>=SETTINGS['min_air_s']-1e-6) & own
 valid=td & (peak>=.008) & (advance.gather(1,index)[:,0]>=SETTINGS['min_forward_m']) & (lead.gather(1,index)[:,0]>=SETTINGS['min_lead_m']) & other & safe & ~success
 pending=(pending | valid) & own & other & safe & ~success
 hold=torch.where(pending,hold+dt,0.)
 just_success=pending & (hold>=SETTINGS['landing_hold_s']-1e-6) & ~success
 success=success | just_success
 peak=torch.where(own,torch.zeros_like(peak),peak)
 return peak,pending,hold,success,valid,just_success

class LandingTask:
 def __init__(self,env,path,usd_path):
  self.env=env;self.path=str(Path(path).resolve());self.bank=validate_bank(json.loads(Path(path).read_text()));self.device=env.device
  if self.bank['joint_names']!=env.robot.joint_names:raise ValueError('Landing bank joint ordering mismatch')
  if Path(self.bank['model_usd']).resolve()!=Path(usd_path).resolve():raise ValueError('Landing bank model differs')
  self.tensors={k:torch.tensor([s[k] for s in self.bank['states']],device=self.device,dtype=torch.float32) for k in ('root_state','joint_pos','joint_vel','joint_targets','actions','raw_actions','previous_actions','previous_raw_actions','gait_phase')}
  self.goals=torch.tensor([s['goal_swing_side'] for s in self.bank['states']],device=self.device,dtype=torch.long)
  n=env.num_envs;self.goal=torch.zeros(n,device=self.device,dtype=torch.long);self.indices=torch.zeros_like(self.goal)
  self.peak=torch.zeros(n,device=self.device);self.pending=torch.zeros(n,device=self.device,dtype=torch.bool);self.hold=torch.zeros_like(self.peak);self.success=torch.zeros_like(self.pending)
  self.touch_paid=torch.zeros_like(self.pending);self.air_paid=torch.zeros_like(self.pending)
  self.valid=torch.zeros_like(self.pending);self.just_success=torch.zeros_like(self.pending)
  limits=env.robot.data.joint_pos_limits[0]
  for state in self.bank['states']:
   q=torch.tensor(state['joint_pos'],device=self.device)
   if ((q<limits[:,0]-.01)|(q>limits[:,1]+.01)).any():raise ValueError('Landing joints outside mechanical limits')
 def reset(self,env_ids,state_indices=None):
  e=self.env;ids=torch.as_tensor(env_ids,device=e.device,dtype=torch.long);chosen=torch.randint(len(self.goals),(len(ids),),device=e.device) if state_indices is None else torch.as_tensor(state_indices,device=e.device,dtype=torch.long);
  if chosen.shape!=ids.shape or ((chosen<0)|(chosen>=len(self.goals))).any():raise ValueError('Invalid landing state indices')
  self.indices[ids]=chosen;self.goal[ids]=self.goals[chosen]
  root=self.tensors['root_state'][chosen].clone();root[:,:3]+=e.scene.env_origins[ids]
  pos=self.tensors['joint_pos'][chosen];vel=self.tensors['joint_vel'][chosen]
  e.robot.write_root_state_to_sim(root,env_ids=ids);e.robot.write_joint_state_to_sim(pos,vel,env_ids=ids)
  for k in ('actions','raw_actions','previous_actions','previous_raw_actions'):getattr(e,k)[ids]=self.tensors[k][chosen]
  e._joint_targets[ids]=self.tensors['joint_targets'][chosen]
  e.robot.set_joint_position_target(e._joint_targets[ids],joint_ids=e._joint_ids,env_ids=ids)
  e._gait_phase[ids]=self.tensors['gait_phase'][chosen];e._previous_joint_velocity[ids]=vel[:,e._joint_ids]
  e._foot_contact[ids]=True;e._last_touchdown[ids]=1-self.goal[ids];e._last_qualified_side[ids]=1-self.goal[ids]
  from humanoid_walk_rewards import planar_heading
  e._episode_heading[ids]=planar_heading(root[:,3:7]);e._previous_root_pos[ids]=root[:,:3];e._episode_start_pos[ids]=root[:,:3]
  for value in (self.peak,self.hold):value[ids]=0
  for value in (self.pending,self.success,self.touch_paid,self.air_paid,self.valid,self.just_success):value[ids]=False
 def update_events(self):
  # Called before done calculation: successful landings terminate on this frame.
  from isaaclab.utils.math import quat_apply
  e=self.env;data=e.robot.data;points=e._g1_sole_support_vertices;n=points.shape[1]
  quat=data.body_link_quat_w[:,e._feet_ids,None,:].expand(-1,-1,n,-1)
  local=points.unsqueeze(0).expand(e.num_envs,-1,-1,-1)
  rotated=quat_apply(quat.reshape(-1,4),local.reshape(-1,3)).reshape(e.num_envs,2,n,3)
  heights=data.body_link_pos_w[:,e._feet_ids,2]+rotated[:,:,:,2].amin(2)-e.scene.env_origins[:,None,2]
  height=data.root_pos_w[:,2]-e.scene.env_origins[:,2]
  safe=(-data.projected_gravity_b[:,2]>math.cos(math.radians(25))) & (height>.26) & ~e._physical_fall_mask
  self.peak,self.pending,self.hold,self.success,self.valid,self.just_success=landing_event_step(e._foot_contact,self.goal,heights,e._foot_air_time,e._touchdown_air_time,e._foot_forward_advance,e._landing_lead,safe,self.peak,self.pending,self.hold,self.success,e.step_dt)
 def reward(self,common,normal_forces):
  e=self.env
  velocity,angular,gravity,height,contact,sole_height,sole_velocity,phase,q,dq,ddq,torque,action_delta,limits,roll_deviation,undesired,terminated,target_height,target_speed,stance_fraction,clearance=common
  _,penalties=g1_walking_terms(*common)
  safe=(-gravity[:,2]>math.cos(math.radians(25))) & (height>.26) & ~e._physical_fall_mask
  valid,just_success=self.valid,self.just_success
  own=contact.gather(1,self.goal[:,None])[:,0];other=contact.gather(1,1-self.goal[:,None])[:,0]
  h=sole_height.gather(1,self.goal[:,None])[:,0];air=e._foot_air_time.gather(1,self.goal[:,None])[:,0]
  other_load=normal_forces.gather(1,1-self.goal[:,None])[:,0];support=(other_load/10).clamp(0,1)*other*safe
  lift=(h/.01).clamp(0,1)*torch.exp(-((h-.03).clamp(min=0)/.02).square())
  relative=(e._foot_forward_advance-e._body_forward_advance).gather(1,self.goal[:,None])[:,0]
  rewards={'goal_lift':.6*lift*(.2+.8*(~own).float())*support*(1-air/.6).clamp(0,1),
    'goal_forward_swing':.8*(relative/.02).clamp(0,1)*lift*(~own)*support,
    'track_lin_vel_xy':.5*normalized_velocity_tracking(velocity,.2)*safe,
    'forward_progress':(e._forward_displacement/e.step_dt/.2).clamp(-1,1)*safe}
  penalties['action_rate']=.02*action_delta.square().sum(1);penalties['flat_orientation']=2*gravity[:,:2].square().sum(1);penalties['joint_deviation_legs']=.1*roll_deviation.abs().sum(1)
  loads=normal_forces.clamp(min=0)*contact;penalties['feet_slide']=(sole_velocity[:,:,:2].norm(dim=-1)*loads).sum(1)/loads.sum(1).clamp(min=1)
  penalties['long_goal_air']=((air-.3).clamp(min=0)/.3).square();penalties['time_cost']=torch.full_like(air,.1)
  new_touch=valid & ~self.touch_paid;self.touch_paid|=valid
  new_air=(air>=.05)&(h>=.008)&support.bool()&~self.air_paid;self.air_paid|=new_air
  event=SETTINGS['success_bonus']*just_success.float()+SETTINGS['touchdown_bonus']*new_touch.float()+SETTINGS['liftoff_bonus']*new_air.float()-SETTINGS['failure_cost']*e._physical_fall_mask.float()-SETTINGS['timeout_cost']*(e.reset_time_outs & ~self.success).float()
  e.extras['log']={**{f'Reward/{k}':v.mean() for k,v in rewards.items()},**{f'Penalty/{k}':v.mean() for k,v in penalties.items()},
   'Landing/success_event':just_success.float().mean(),'Landing/forward_touchdown_event':new_touch.float().mean(),'Landing/goal_air_s':air.mean(),'Landing/goal_height_m':h.mean(),'Landing/goal_right_fraction':self.goal.float().mean(),'Landing/physical_failure':e._physical_fall_mask.float().mean(),'Landing/tilt_deg':torch.rad2deg(torch.acos((-gravity[:,2]).clamp(-1,1))).mean()}
  if hasattr(e,'_eval_snapshot'):
   e._eval_snapshot['landing_success_event']=just_success.clone();e._eval_snapshot['landing_goal_side']=self.goal.clone();e._eval_snapshot['valid_forward_landing_count']=new_touch.float();e._eval_snapshot['clearance_reward_rate']=rewards['goal_lift'].clone()
  return (sum(rewards.values())-sum(penalties.values()))*e.step_dt+event
