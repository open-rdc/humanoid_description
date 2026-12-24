"""Summarize pre-reset policy samples; no changes to policy or physics."""
from humanoid_stand_rewards import summarize_evaluation


def summarize_walking_evaluation(samples, step_dt):
    summary = summarize_evaluation(samples, step_dt)
    episodes = []
    first = 0
    for index, row in enumerate(samples):
        reasons = [key for key in ('height_fail','tilt_fail','knee_fail','drift_fail') if row.get(key, False)]
        if reasons or row.get('timeout', False):
            event = {'start_sample': first, 'end_sample': index,
                'duration_s': (index-first+1)*step_dt, 'reasons': reasons,
                'timeout': bool(row.get('timeout', False)),
                'forward_distance_m': row['forward_distance_m'],
                'height_m': row['height_m'], 'tilt_deg': row['tilt_deg'],
                'forward_speed_m_s': row['root_forward_velocity_m_s'],
                'knee_contact_bodies': {key.split('/',1)[1]: value for key,value in row.items()
                    if key.startswith('knee_force_n/') and value > 1.0}}
            episodes.append(event); first = index+1
    summary['episodes'] = episodes
    summary['mean_completed_duration_s'] = sum(e['duration_s'] for e in episodes)/len(episodes) if episodes else None
    summary['mean_completed_forward_distance_m'] = sum(e['forward_distance_m'] for e in episodes)/len(episodes) if episodes else None
    summary['total_forward_distance_m'] = sum(r['forward_delta_m'] for r in samples)
    summary['mean_forward_speed_m_s'] = summary['total_forward_distance_m']/(len(samples)*step_dt)
    summary['feet'] = {}
    all_slip = []
    all_valid = []
    for foot in (0,1):
        prefix=f'foot/{foot}/'
        contact=[r for r in samples if r[prefix+'contact']]
        valid=[r for r in contact if r[prefix+'contact_point_valid']]
        airborne=[r for r in samples if not r[prefix+'contact']]
        slips=[r[prefix+'slip_m_s'] for r in valid]
        all_slip.extend(slips);all_valid.extend(valid)
        summary['feet'][str(foot)]={
            'contact_fraction':len(contact)/len(samples),
            'valid_contact_point_fraction':len(valid)/len(contact) if contact else None,
            'mean_contact_slip_m_s':sum(slips)/len(slips) if slips else None,
            'contact_slip_over_0_02_fraction':sum(v>.02 for v in slips)/len(slips) if slips else None,
            'max_swing_clearance_m':max((r[prefix+'exact_sole_height_m'] for r in airborne),default=None),
            'swing_clearance_over_0_01_fraction':sum(r[prefix+'exact_sole_height_m']>=.01 for r in airborne)/len(airborne) if airborne else None,
            'touchdowns':sum(r[prefix+'touchdown'] for r in samples),
            'liftoffs':sum(r[prefix+'liftoff'] for r in samples),
            'max_contact_force_n':max(r[prefix+'normal_force_n'] for r in samples),
            'mean_bbox_height_underestimate_m':sum(r[prefix+'exact_sole_height_m']-r[prefix+'bbox_sole_height_m'] for r in samples)/len(samples),
        }
    summary['mean_contact_slip_m_s']=sum(all_slip)/len(all_slip) if all_slip else None
    summary['contact_slip_over_0_02_fraction']=sum(v>.02 for v in all_slip)/len(all_slip) if all_slip else None
    summary['valid_forward_landing_count']=sum(r.get('valid_forward_landing_count',0) for r in samples)
    summary['mean_action_clipping_fraction']=sum(r['clipped_action_fraction'] for r in samples)/len(samples)
    summary['mean_torque_saturation_fraction']=sum(r['torque_saturation_fraction'] for r in samples)/len(samples)
    summary['joint_peak_torque_nm']={key.split('/')[1]:max(abs(r[key]) for r in samples)
        for key in samples[0] if key.startswith('joint/') and key.endswith('/torque_nm')}
    return summary
