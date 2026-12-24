"""Standing-only objective: no velocity command, gait clock, swing or landing credit."""
import torch


def standing_terms(gravity_b, linear_velocity_w, angular_velocity_b, height,
                   displacement_xy, contact, sole_velocity, com_offset_xy,
                   joint_velocity, joint_acceleration, action_delta, actions,
                   terminated, reference_height):
    upright_error=gravity_b[:, :2].square().sum(dim=1)
    horizontal_speed=linear_velocity_w[:, :2].square().sum(dim=1)
    both=contact.all(dim=1).float()
    rewards={
        'alive':torch.ones_like(height),
        'upright':torch.exp(-upright_error/0.03),
        'height':torch.exp(-((height-reference_height)/0.035).square()),
        'position':0.5*torch.exp(-displacement_xy.square().sum(dim=1)/0.05**2),
        'stillness':0.5*torch.exp(-horizontal_speed/0.15**2),
        'double_support':0.75*both,
        'com_support':0.75*torch.exp(-(com_offset_xy / com_offset_xy.new_tensor([0.02,0.06])).square().sum(dim=1)),
    }
    penalties={
        'tilt':2.0*upright_error,
        'height_error':0.25*((height-reference_height)/0.05).square().clamp(max=16.),
        'vertical_velocity':0.2*linear_velocity_w[:,2].square(),
        'angular_velocity':0.04*angular_velocity_b[:,:2].square().sum(dim=1)+0.02*angular_velocity_b[:,2].square(),
        'foot_slip':0.3*(sole_velocity[:,:,:2].square().sum(dim=-1)*contact).sum(dim=1),
        'foot_lift':0.25*(~contact).float().sum(dim=1),
        'joint_velocity':1e-4*joint_velocity.square().sum(dim=1),
        'joint_acceleration':5e-8*joint_acceleration.square().sum(dim=1),
        'action_rate':0.01*action_delta.square().sum(dim=1),
        'action_magnitude':0.002*actions.square().sum(dim=1),
        'termination':1.0*terminated.float(),
    }
    return rewards,penalties


def summarize_evaluation(samples, step_dt):
    if not samples:
        raise ValueError('No evaluation samples')
    durations=[];falls=0;drift_resets=0;timeouts=0;current_steps=0
    for sample in samples:
        current_steps+=1
        physical_fall=any(sample.get(key,False) for key in ('height_fail','tilt_fail','knee_fail'))
        failed=physical_fall or sample.get('drift_fail',False)
        if failed or sample['timeout']:
            durations.append(current_steps*step_dt)
            falls+=int(physical_fall)
            drift_resets+=int(sample.get('drift_fail',False) and not physical_fall)
            timeouts+=int(sample['timeout'] and not failed)
            current_steps=0
    return {
        'duration_s':len(samples)*step_dt,
        'falls':falls,'drift_only_resets':drift_resets,'failed_episodes':falls+drift_resets,
        'full_episode_timeouts':timeouts,
        'completed_episode_durations_s':durations,
        'unfinished_episode_duration_s':current_steps*step_dt,
        'mean_height_m':sum(s['height_m'] for s in samples)/len(samples),
        'max_tilt_deg':max(s['tilt_deg'] for s in samples),
        'mean_horizontal_speed_m_s':sum(s['horizontal_speed_m_s'] for s in samples)/len(samples),
        'max_drift_m':max(s['drift_m'] for s in samples),
        'double_support_fraction':sum(s['double_support'] for s in samples)/len(samples),
        'both_airborne_fraction':sum(s['both_airborne'] for s in samples)/len(samples),
        'termination_counts':{key:sum(s.get(key,False) for s in samples) for key in ('height_fail','tilt_fail','knee_fail','drift_fail')},
    }


def scale_standing_terms(rewards, penalties, step_dt):
    """Integrate reward/penalty rates; a fall is a one-time event cost."""
    if step_dt<=0:
        raise ValueError('Policy dt must be positive')
    return ({key:value*step_dt for key,value in rewards.items()},
            {key:(value if key=='termination' else value*step_dt) for key,value in penalties.items()})
