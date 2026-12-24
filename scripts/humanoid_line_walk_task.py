"""v27: observable line tracking and loaded-contact slip cost, v26 mechanics."""
import json
from pathlib import Path
import torch
from humanoid_straight_walk_task import StraightWalkTask
from humanoid_sustain_task import mirror_sustain_observations
from humanoid_step_reference import mirror_action_tensor

SETTINGS={'target_forward_m_s':.12,'observation_space':72,'line_offset_observation_scale_m':.3,
 'line_offset_cost_scale_m':.15,'line_offset_cost_weight':.5,'heading_cost_scale_rad':.25,
 'heading_cost_weight':.5,'loaded_slip_scale_m_s':.06,'loaded_slip_weight':.4,
 'elapsed_observation_cap_s':20.,'external_support':False,'horizons_s':[20.,40.,60.]}

def line_geometry(position,start,heading,quaternion):
    lateral=torch.stack((-heading[:,1],heading[:,0],torch.zeros_like(heading[:,0])),1)
    offset=((position-start)*lateral).sum(1)
    w,x,y,z=quaternion.unbind(-1)
    yaw=torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
    delta=yaw-torch.atan2(heading[:,1],heading[:,0])
    return offset,torch.atan2(torch.sin(delta),torch.cos(delta))

def line_costs(offset,yaw,loads,speed,weight):
    shares=(loads/weight).clamp(0,1)
    return {'offset':.5*(offset/.15).square().clamp(max=4),
      'heading':.5*(yaw/.25).square().clamp(max=4),
      'loaded_slip':.4*((speed/.06).square().clamp(max=4)*shares).sum(1)}

def mirror_line_observations(obs):
    if obs.shape[-1]!=72:raise ValueError('Line walking expects72 observations')
    out=obs.clone();out[...,:69]=mirror_sustain_observations(obs[...,:69])
    out[...,69:71]=-obs[...,69:71];return out

def line_symmetry_augmentation(obs=None,actions=None,env=None):
    if obs is not None:
        mirrored=mirror_line_observations(obs) if isinstance(obs,torch.Tensor) else obs.apply(mirror_line_observations)
        obs=torch.cat((obs,mirrored),0)
    if actions is not None:actions=torch.cat((actions,mirror_action_tensor(actions)),0)
    return obs,actions

def initialize_line_actor(runner,checkpoint,model_usd):
    from humanoid_loadshift_task import configure_loadshift_policy
    checkpoint=Path(checkpoint).resolve();meta=json.loads((checkpoint.parent/'task_config.json').read_text())
    if meta.get('g1_profile')!='sustain' or not meta.get('straight_walk') or meta.get('observation_space') not in (69,72):raise ValueError('Line initialization requires saved straight-walking actor')
    if Path(meta['model_usd']).resolve()!=Path(model_usd).resolve():raise ValueError('Source USD differs')
    configure_loadshift_policy(runner)
    saved=torch.load(str(checkpoint),map_location=runner.device,weights_only=False)['model_state_dict'];current=runner.alg.policy.state_dict();copied=[]
    for name,value in saved.items():
        if not (name.startswith('actor.') or name in ('log_std','std')):continue
        if name=='actor.0.weight' and value.shape[1]==69 and current[name].shape[1]==72:
            padded=torch.zeros_like(current[name]);padded[:,:69]=value;value=padded
        if name not in current or value.shape!=current[name].shape:raise ValueError('Actor shape mismatch '+name)
        current[name]=value;copied.append(name)
    if not copied:raise ValueError('No actor parameters')
    runner.alg.policy.load_state_dict(current,strict=True);return copied

class LineWalkTask(StraightWalkTask):
    def line_state(self):
        e=self.env;return line_geometry(e.robot.data.root_pos_w,e._episode_start_pos,e._episode_heading,e.robot.data.root_quat_w)

    def observation_features(self):
        features=super().observation_features()
        # Retain exactly the v26 prefix through20s, then bound the old clock.
        # This prevents ever-growing elapsed/6 inputs during long continuation.
        features[:,18]=features[:,18].clamp(max=20/6)
        offset,yaw=self.line_state()
        return torch.cat((features,(offset/.3).clamp(-3,3)[:,None],torch.sin(yaw)[:,None],torch.cos(yaw)[:,None]),1)

    def reward(self,common,normal_forces):
        value=super().reward(common,normal_forces);e=self.env
        offset,yaw=self.line_state();loads,speed,_=self.state()
        terms=line_costs(offset,yaw,loads,speed,self.total_weight)
        value-=sum(terms.values())*e.step_dt
        e.extras['log'].update({'LinePenalty/'+k:v.mean() for k,v in terms.items()})
        e.extras['log'].update({'Line/abs_heading_deg':torch.rad2deg(yaw).abs().mean(),'Line/abs_offset_m':offset.abs().mean(),'Line/horizon_s':torch.tensor(e.cfg.episode_length_s,device=e.device)})
        if hasattr(e,'_eval_snapshot'):e._eval_snapshot.update(line_lateral_m=offset.clone(),line_heading_rad=yaw.clone())
        return value
