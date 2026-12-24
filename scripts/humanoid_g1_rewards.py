"""Fresh G1-inspired velocity-walking objective for the approved 6-DOF robot.

Reference: unitreerobotics/unitree_rl_lab, commit 4960b84732b0c2ec593dccbfe963fda1bcd7b1e3,
robots/g1/29dof/velocity_env_cfg.py and locomotion/mdp/rewards.py.
Independent tensor implementation; not a reproduction of G1's full training stack.
The clearance objective is adapted to actual soles, supported swing and this
robot's size. No legacy standing, marching, swing-knee or forward-step rewards.
"""
import math
import torch

REFERENCE_COMMIT = '4960b84732b0c2ec593dccbfe963fda1bcd7b1e3'
WEIGHTS = {'track_lin_vel_xy': 1.0, 'track_ang_vel_z': 0.5, 'alive': 0.15,
           'base_linear_velocity': 2.0, 'base_angular_velocity': 0.05,
           'joint_vel': 0.001, 'joint_acc': 2.5e-7, 'action_rate': 0.05,
           'dof_pos_limits': 5.0, 'energy': 2e-5, 'joint_deviation_legs': 1.0,
           'flat_orientation': 5.0, 'base_height': 10.0, 'gait': 0.5,
           'feet_slide': 0.2, 'feet_clearance': 1.0, 'undesired_contacts': 1.0}


def g1_walking_terms(velocity, angular_velocity, gravity, height, contact,
                     sole_height, sole_velocity, phase, joint_pos, joint_vel,
                     joint_acc, applied_torque, action_delta, soft_limits,
                     hip_roll_deviation, undesired_contacts, terminated,
                     target_height, target_speed=0.3, stance_fraction=0.55,
                     clearance=0.025):
    """Return reward/penalty RATES; caller integrates all terms by policy dt.

    velocity is expressed in the gravity-aligned physical heading frame. The
    physical forward axis is selected by the environment, not this function.
    """
    w = WEIGHTS
    planar_error = (velocity[:, 0] - target_speed).square() + velocity[:, 1].square()
    phases = torch.stack((phase, (phase + 0.5).remainder(1.0)), dim=1)
    desired_contact = phases < stance_fraction
    supported_swing = ~desired_contact & ~contact & contact.flip(dims=(1,))
    lift_tracking = torch.exp(-((sole_height - clearance) / 0.015).square())
    # Actual support and actual clearance prevent a no-motion clearance bonus.
    lift = lift_tracking * (sole_height / 0.008).clamp(0, 1) * supported_swing
    rewards = {
        'track_lin_vel_xy': w['track_lin_vel_xy'] * torch.exp(-planar_error / 0.25),
        'track_ang_vel_z': w['track_ang_vel_z'] * torch.exp(-angular_velocity[:, 2].square() / 0.25),
        'alive': w['alive'] * (~terminated).float(),
        'gait': w['gait'] * (contact == desired_contact).float().sum(dim=1),
        'feet_clearance': w['feet_clearance'] * lift.sum(dim=1),
    }
    limit_violation = ((soft_limits[..., 0] - joint_pos).clamp(min=0)
                       + (joint_pos - soft_limits[..., 1]).clamp(min=0)).sum(dim=1)
    penalties = {
        'base_linear_velocity': w['base_linear_velocity'] * velocity[:, 2].square(),
        'base_angular_velocity': w['base_angular_velocity'] * angular_velocity[:, :2].square().sum(dim=1),
        'joint_vel': w['joint_vel'] * joint_vel.square().sum(dim=1),
        'joint_acc': w['joint_acc'] * joint_acc.square().sum(dim=1),
        'action_rate': w['action_rate'] * action_delta.square().sum(dim=1),
        'dof_pos_limits': w['dof_pos_limits'] * limit_violation,
        'energy': w['energy'] * (joint_vel.abs() * applied_torque.abs()).sum(dim=1),
        'joint_deviation_legs': w['joint_deviation_legs'] * hip_roll_deviation.abs().sum(dim=1),
        'flat_orientation': w['flat_orientation'] * gravity[:, :2].square().sum(dim=1),
        'base_height': w['base_height'] * (height - target_height).square(),
        'feet_slide': w['feet_slide'] * (sole_velocity[:, :, :2].norm(dim=-1) * contact).sum(dim=1),
        'undesired_contacts': w['undesired_contacts'] * undesired_contacts,
    }
    return rewards, penalties
