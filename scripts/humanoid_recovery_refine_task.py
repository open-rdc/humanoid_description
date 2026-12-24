"""v35: same v34 reward; extra practice of original grounded pose15."""
import torch
from humanoid_speed_refine_task import SpeedRefineWalkTask
from humanoid_robust_walk_task import perturb_grounded_reset
SETTINGS={'focused_pose_index':15,'focus_env_modulus':8,'focus_env_remainder':3,
 'focus_fraction_64envs':.125,'focus_yaw_deg':0.,'focus_velocity_jitter':False,
 'rewards_changed':False,'motor_feedback_changed':False,'external_support':False}

def focus_mask(ids):
    return ids % 8 == 3

class RecoveryRefineWalkTask(SpeedRefineWalkTask):
    def reset(self,env_ids,state_indices=None):
        e=self.env;ids=torch.as_tensor(env_ids,device=e.device,dtype=torch.long)
        # Explicit state indices remain available for diagnostic evaluation.
        if state_indices is not None:
            return super().reset(ids,state_indices)
        chosen=torch.randint(len(self.goals),(len(ids),),device=e.device)
        focused=focus_mask(ids)&(e.num_envs>1)
        chosen[focused]=15
        super().reset(ids,chosen)
        selected=ids[focused]
        if len(selected) and hasattr(self,'perturbed'):
            # Preserve inherited materials, remove yaw/velocity jitter only here.
            perturb_grounded_reset(e,self,selected,torch.zeros(len(selected),device=e.device),
                torch.zeros(len(selected),2,device=e.device),torch.zeros(len(selected),6,device=e.device))
