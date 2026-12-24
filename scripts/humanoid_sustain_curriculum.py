"""Opt-in v25 horizon curriculum; v24 mechanics, observations and rewards retained."""
import json
import math
import torch
from pathlib import Path

STAGES=((500,8.),(500,12.),(500,20.))

def learn_sustain_curriculum(runner,env,log_dir,metadata):
    """Use global iteration numbers 0..1499; preserve optimizer across stages."""
    if runner.current_learning_iteration!=0:
        raise ValueError('Horizon curriculum requires a new run initialized from an actor')
    raw=env.unwrapped
    metadata.update(task_version='g1_walk_v25_long_sustain_plusx',
        task_objective='continue loaded forward walking across 8s,12s,20s horizons',
        horizon_curriculum=[{'updates':n,'horizon_s':s} for n,s in STAGES],
        elapsed_observation='original elapsed/6 retained, including values above one',
        rewards_changed=False)
    if metadata.get('straight_walk'):
        metadata.update(task_version='g1_walk_v26_straight_plusx',
            task_objective='straight +X walking across 8s,12s,20s with lateral/heading costs',rewards_changed=True)
    stages=STAGES
    if metadata.get('track_line'):
        stages=((500,20.),(500,40.),(500,60.))
        metadata.update(task_version='g1_walk_v27_line_plusx',
            task_objective='same-speed line tracking across20s,40s,60s; loaded slip cost',
            horizon_curriculum=[{'updates':n,'horizon_s':s} for n,s in stages],
            elapsed_observation='original elapsed/6 capped at20/6; line offset,sin yaw,cos yaw appended',rewards_changed=True)
    if metadata.get('robust_walk'):
        stages=((500,60.),(500,90.),(500,120.))
        metadata.update(task_version='g1_walk_v28_robust_plusx',
            task_objective='same-speed robust continuation across60s,90s,120s',
            horizon_curriculum=[{'updates':n,'horizon_s':s} for n,s in stages],
            rewards_changed=False,reset_distribution='half original bank;half mild yaw/velocity variation',
            domain_randomization='half nominal robot materials;quarter0.9 friction;quarter1.1 friction;fixed ground')
    if metadata.get('recenter_walk'):
        stages=((500,30.),(500,60.),(500,120.))
        metadata.update(task_version='g1_walk_v29_recenter_plusx',
            task_objective='same-speed recentering across30s,60s,120s',
            horizon_curriculum=[{'updates':n,'horizon_s':s} for n,s in stages],
            rewards_changed=True,elapsed_observation='elapsed/6 capped at20/6;line offset observation retained to+/-3m')
    if metadata.get('pace_walk'):
        stages=((500,30.),(500,60.),(500,120.))
        metadata.update(task_version='g1_walk_v30_pace_plusx',
            task_objective='COM speed0.12m/s and damped line tracking across30s,60s,120s',
            horizon_curriculum=[{'updates':n,'horizon_s':s} for n,s in stages],rewards_changed=True)
    if metadata.get('line_refine_walk'):
        metadata.update(task_version='g1_walk_v31_line_refine_plusx',
            task_objective='preserve v30 pace with modest line refinement across30s,60s,120s',
            rewards_changed=True)
    if metadata.get('conservative_refine'):
        metadata.update(task_version='g1_walk_v32_conservative_refine_plusx',
            task_objective='v30 actor/critic with small fixed PPO updates; v31 line rewards')
    if metadata.get('stability_refine'):
        stages=((500,120.),(500,120.),(500,120.))
        metadata.update(task_version='g1_walk_v33_stability_refine_plusx',
            task_objective='retain v32 model499 line performance with lower fixed updates at120s',
            horizon_curriculum=[{'updates':n,'horizon_s':seconds} for n,seconds in stages])
    if metadata.get('speed_refine'):
        metadata.update(task_version='g1_walk_v34_speed_refine_plusx',
            task_objective='v33 model499 continuation with15percent stronger speed reward at120s')
    if metadata.get('recovery_refine'):
        metadata.update(task_version='g1_walk_v35_recovery_refine_plusx',
            task_objective='same v34 rewards with pose15 practice at120s',
            reset_distribution='7/8 original bank;1/8 pose15 zero jitter; inherited materials')
    Path(log_dir,'humanoid_sustain_curriculum.py').write_text(Path(__file__).read_text())
    for index,(updates,seconds) in enumerate(stages):
        if index:runner.current_learning_iteration+=1
        raw.cfg.episode_length_s=seconds
        env.max_episode_length=math.ceil(seconds/raw.step_dt)
        metadata.update(episode_length_s=seconds,curriculum_stage=index+1)
        Path(log_dir,'task_config.json').write_text(json.dumps(metadata,indent=2))
        # Start each stage from the original grounded state bank; no artificial support.
        with torch.inference_mode():
            env.reset()
        print(f'SUSTAIN CURRICULUM stage={index+1}/3 horizon={seconds}s updates={updates} first_iteration={runner.current_learning_iteration}',flush=True)
        runner.learn(num_learning_iterations=updates,init_at_random_ep_len=False)
        Path(log_dir,f"stage_{index+1}_config.json").write_text(json.dumps(metadata,indent=2))
