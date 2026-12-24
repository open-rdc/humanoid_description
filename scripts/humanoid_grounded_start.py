"""Temporary finite support before a free-base start; never a walking aid."""
import torch

SETTINGS=dict(preparation_s=1.,release_ramp_s=.2,root_target_lowering_m=.002,
              translation_stiffness=1000.,translation_damping=60.,
              rotation_stiffness=30.,rotation_damping=3.,
              weight_support_fraction=.3,max_force_n=100.,max_torque_nm=10.)


def preparation_wrench(position_error,rotation_error,linear_velocity,angular_velocity,
                       weight,enabled,fraction=1.):
    force=1000.*position_error-60.*linear_velocity
    force[:,2]+=.3*weight
    torque=30.*rotation_error-3.*angular_velocity
    force=force.clamp(-100,100)*enabled[:,None]*fraction
    torque=torque.clamp(-10,10)*enabled[:,None]*fraction
    return force[:,None,:],torque[:,None,:]


def release_support(robot):
    composer=robot.permanent_wrench_composer
    composer.reset()
    if composer.active or composer.composed_force_as_torch.abs().any() or composer.composed_torque_as_torch.abs().any():
        raise RuntimeError('Temporary support was not completely removed')


def reset_nominal_start(env,goal_sides):
    """Single initialization only. No root/joint writes during preparation/motion."""
    from humanoid_g1_frames import forward_heading
    ids=torch.arange(env.num_envs,device=env.device)
    env._reset_idx(ids)
    q=env.robot.data.default_joint_pos.clone();dq=torch.zeros_like(q)
    root=env.robot.data.default_root_state.clone();root[:,:3]+=env.scene.env_origins;root[:,7:]=0
    env.robot.write_root_state_to_sim(root);env.robot.write_joint_state_to_sim(q,dq)
    env.robot.set_joint_position_target(q)
    for name in ('actions','raw_actions','previous_actions','previous_raw_actions'):getattr(env,name).zero_()
    env._joint_targets[:]=q[:,env._joint_ids];env._previous_joint_velocity.zero_();env._joint_acceleration.zero_()
    env._gait_phase.zero_();env._foot_contact.zero_();env._foot_air_time.zero_();env._touchdown_air_time.zero_()
    env._swing_started.zero_();env._foot_forward_advance.zero_();env._body_forward_advance.zero_();env._forward_displacement.zero_()
    env._episode_heading[:]=forward_heading(root[:,3:7],env.cfg.forward_axis_sign)
    env._episode_start_pos[:]=root[:,:3];env._previous_root_pos[:]=root[:,:3];env.episode_length_buf.zero_()
    env._landing_task.goal[:]=torch.as_tensor(goal_sides,device=env.device)
    for name in ('success','valid','just_success','pending','touch_paid','air_paid'):getattr(env._landing_task,name).zero_()
    env._landing_task.peak.zero_();env._landing_task.hold.zero_()
    release_support(env.robot)
    env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.physics_dt)
    return root.clone()


def prepare_grounded_start(env,enabled,render=False,on_frame=None):
    """Hold PD targets while applying bounded support, then taper it to zero.

    Preparation contains real physics steps but no RL rewards, episode steps,
    reset checks or policy actions. Root remains dynamic. Both feet must become
    grounded before starting motion; caller decides readiness from the report.
    """
    from isaaclab.utils.math import quat_box_minus
    enabled=torch.as_tensor(enabled,device=env.device,dtype=torch.bool)
    root_id=env.robot.body_names.index('waist_link')
    body_ids=torch.tensor([root_id],device=env.device,dtype=torch.int32)
    weight=float(env.robot.root_physx_view.get_masses()[0].sum())*9.81
    target_position=env.robot.data.root_pos_w.clone();target_position[:,2]-=.002
    target_quaternion=env.robot.data.root_quat_w.clone();zero=torch.zeros(env.num_envs,6,device=env.device)
    stages=[]
    for step in range(round(1.2/env.step_dt)):
        fraction=1. if step*env.step_dt<1. else max(0.,1.-(step*env.step_dt-1.)/.2)
        env._pre_physics_step(zero)
        for _ in range(env.cfg.decimation):
            data=env.robot.data
            forces,torques=preparation_wrench(target_position-data.root_pos_w,
                quat_box_minus(target_quaternion,data.root_quat_w),data.root_lin_vel_w,
                data.root_ang_vel_w,weight,enabled,fraction)
            env.robot.permanent_wrench_composer.set_forces_and_torques(
                forces=forces,torques=torques,body_ids=body_ids,is_global=True)
            env._apply_action();env.scene.write_data_to_sim();env.sim.step(render=False);env.scene.update(env.physics_dt)
        env._update_foot_state()
        if render:env.sim.render()
        if on_frame:on_frame('SUPPORT / PD HOLD' if fraction>0 else 'SUPPORT RELEASED',step)
        if step in (59,71):
            data=env.robot.data
            loads=torch.stack([s.data.force_matrix_w[:,0,0,2].clamp(min=0) for s in env._foot_sensors],1)
            stages.append({'time_s':(step+1)*env.step_dt,'forces_n':loads.detach().cpu().tolist(),
                           'root_speed_m_s':data.root_lin_vel_w.norm(dim=1).cpu().tolist(),
                           'angular_speed_rad_s':data.root_ang_vel_w.norm(dim=1).cpu().tolist(),
                           'tilt_deg':torch.rad2deg(torch.acos((-data.projected_gravity_b[:,2]).clamp(-1,1))).cpu().tolist()})
    release_support(env.robot)
    env.scene.write_data_to_sim()
    env._gait_phase.zero_();env.episode_length_buf.zero_()
    env._foot_air_time.zero_();env._touchdown_air_time.zero_();env._swing_started.zero_()
    env._previous_joint_velocity[:]=env.robot.data.joint_vel[:,env._joint_ids];env._joint_acceleration.zero_()
    env._previous_root_pos[:]=env.robot.data.root_pos_w;env._episode_start_pos[:]=env.robot.data.root_pos_w
    env._gait_phase.zero_()
    return stages
