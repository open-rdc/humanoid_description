"""v26: opt-in straight +X continuation, retaining v24 mechanics/69 observations."""
import torch
from humanoid_sustain_task import SustainTask

SETTINGS={'target_forward_m_s':.12,'forward_rate_weight':2.,'velocity_tracking_weight':1.,
 'lateral_velocity_weight':2.,'lateral_velocity_scale_m_s':.15,'lateral_offset_weight':.5,
 'lateral_offset_scale_m':.3,'heading_weight':.5,'backward_weight':1.,
 'stalled_weight':.25,'stalled_grace_s':2.,'external_support':False}

def directional_terms(vx,vy,offset,heading_cos,safe,bearing,elapsed):
    """Rates in the fixed initial heading; no positive reward for stationary feet."""
    moving=(vx/.04).clamp(0,1)
    gate=(safe&bearing).float()
    return {
      'forward':2*(vx/.12).clamp(0,1)*gate,
      'velocity_tracking':torch.exp(-((vx-.12)/.10).square())*moving*gate,
      'lateral_velocity':-2*(vy/.15).square().clamp(max=4),
      'lateral_offset':-.5*(offset/.3).square().clamp(max=4),
      'heading':-.5*(1-heading_cos.clamp(-1,1)),
      'backward':-(-vx/.10).clamp(0,1),
      'stalled':-.25*((.04-vx)/.04).clamp(0,1)*(elapsed>2),
    }

class StraightWalkTask(SustainTask):
    def reward(self,common,normal_forces):
        value=super().reward(common,normal_forces)
        e=self.env;d=e.robot.data;h=e._episode_heading
        lateral=torch.stack((-h[:,1],h[:,0],torch.zeros_like(h[:,0])),1)
        vx=(d.root_lin_vel_w*h).sum(1);vy=(d.root_lin_vel_w*lateral).sum(1)
        offset=((d.root_pos_w-e._episode_start_pos)*lateral).sum(1)
        q=d.root_quat_w;w,x,y,z=q.unbind(-1)
        yaw=torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
        heading_cos=torch.cos(yaw)*h[:,0]+torch.sin(yaw)*h[:,1]
        safe=(-common[2][:,2]>.9063078)&(common[3]>.26)&~e._physical_fall_mask
        loads,speed,_=self.state();total=loads.sum(1);bearing=total>=.7*self.total_weight
        slip=(speed*loads).sum(1)/total.clamp(min=1)
        old_progress=.5*(vx/.05).clamp(-1,1)*safe*bearing*torch.exp(-(slip/.06).square())
        terms=directional_terms(vx,vy,offset,heading_cos,safe,bearing,self.elapsed())
        value+=(sum(terms.values())-old_progress)*e.step_dt
        e.extras['log'].update({'Straight/'+k:v.mean() for k,v in terms.items()})
        e.extras['log']['Reward/forward_progress']=terms['forward'].mean()
        e.extras['log'].update({'Straight/forward_velocity_m_s':vx.mean(),'Straight/abs_lateral_velocity_m_s':vy.abs().mean(),'Straight/abs_offset_m':offset.abs().mean()})
        if hasattr(e,'_eval_snapshot'):
            e._eval_snapshot.update(straight_vx_m_s=vx.clone(),straight_vy_m_s=vy.clone(),straight_lateral_m=offset.clone(),straight_heading_cos=heading_cos.clone())
        return value
