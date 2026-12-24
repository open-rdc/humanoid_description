"""Zero-action physics checks with snapshots taken BEFORE automatic resets."""
import json
import math
from pathlib import Path

import numpy as np
import torch


def foot_collision_geometry(usd_path):
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(usd_path)
    cache = UsdGeom.XformCache()
    geometry, descriptions = [], []
    for name in ("RP_Calf_Foot", "RP_Calf_Foot2"):
        foot = stage.GetPrimAtPath(f"/World/HumanoidRobot/{name}")
        inverse = cache.GetLocalToWorldTransform(foot).GetInverse()
        points, colliders = [], []
        for prim in Usd.PrimRange(foot, Usd.TraverseInstanceProxies()):
            if "/collisions/" not in str(prim.GetPath()):
                continue
            if "PhysicsCollisionAPI" in prim.GetAppliedSchemas():
                colliders.append({"path": str(prim.GetPath()), "type": prim.GetTypeName(),
                                  "enabled": prim.GetAttribute("physics:collisionEnabled").Get(),
                                  "approximation": prim.GetAttribute("physics:approximation").Get()})
            if prim.IsA(UsdGeom.Mesh):
                mesh = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
                matrix = np.asarray(cache.GetLocalToWorldTransform(prim) * inverse)
                points.append(mesh @ matrix[:3, :3] + matrix[3, :3])
        if not points:
            raise RuntimeError(f"No collision mesh for foot {name}")
        geometry.append(np.concatenate(points))
        descriptions.append({"body": name, "colliders": colliders,
                             "vertices": sum(len(p) for p in points)})
    return geometry, descriptions


def capture_state(env, height_fail, tilt_fail, knee_fail, timeout, drift_fail=None):
    from isaaclab.utils.math import quat_apply
    data = env.robot.data
    all_forces = env._debug_contacts.data.net_forces_w[0]
    active = (all_forces.norm(dim=-1) > 1.0).nonzero().flatten().tolist()
    net, filtered, minimum_z = [], [], []
    for index, sensor in enumerate(env._foot_sensors):
        net.append(sensor.data.net_forces_w[0, 0].detach().cpu().tolist())
        filtered.append(sensor.data.force_matrix_w[0, 0, 0].detach().cpu().tolist())
        points = env._diagnostic_foot_vertices[index]
        body_id = env._feet_ids[index]
        quat = data.body_link_quat_w[0, body_id].expand(points.shape[0], -1)
        world = quat_apply(quat, points) + data.body_link_pos_w[0, body_id]
        minimum_z.append(float(world[:, 2].min().item()))
    return {
        "episode_step": int(env.episode_length_buf[0].item()),
        "root_position": data.root_pos_w[0].detach().cpu().tolist(),
        "root_velocity": data.root_lin_vel_w[0].detach().cpu().tolist(),
        "height": float((data.root_pos_w[0, 2] - env.scene.env_origins[0, 2]).item()),
        "tilt_deg": float(torch.rad2deg(torch.acos((-data.projected_gravity_b[0, 2]).clamp(-1, 1))).item()),
        "joint_positions": data.joint_pos[0, env._joint_ids].detach().cpu().tolist(),
        "joint_velocities": data.joint_vel[0, env._joint_ids].detach().cpu().tolist(),
        "applied_torques": data.applied_torque[0, env._joint_ids].detach().cpu().tolist(),
        "foot_filtered_forces": filtered,
        "foot_net_forces": net,
        "foot_contact": env._foot_contact[0].detach().cpu().tolist(),
        "foot_geometry_min_z": minimum_z,
        "contacts": [{"body": env._debug_contacts.body_names[i],
                      "force": all_forces[i].detach().cpu().tolist()} for i in active],
        "termination": {"height": bool(height_fail[0]), "tilt": bool(tilt_fail[0]),
                        "knee": bool(knee_fail[0]), "drift": bool(drift_fail[0]) if drift_fail is not None else False,
                        "timeout": bool(timeout[0])},
    }


def run_zero_action_checks(env, simulation_app, args, usd_path):
    base = env.unwrapped
    geometry, descriptions = foot_collision_geometry(usd_path)
    base._diagnostic_foot_vertices = [torch.tensor(p, dtype=torch.float32, device=base.device) for p in geometry]
    masses = base.robot.root_physx_view.get_masses()[0].detach().cpu().numpy()
    inertia = base.robot.root_physx_view.get_inertias()[0].detach().cpu().numpy()
    actuator = base.robot.actuators['legs']
    from isaaclab.utils.math import quat_apply
    data = base.robot.data
    center_of_mass = (data.body_com_pos_w[0].detach().cpu().numpy() * masses[:, None]).sum(axis=0) / masses.sum()
    initial_soles = []
    for i, vertices in enumerate(base._diagnostic_foot_vertices):
        body_id = base._feet_ids[i]
        world = quat_apply(data.body_link_quat_w[0, body_id].expand(len(vertices), -1), vertices) + data.body_link_pos_w[0, body_id]
        world = world.detach().cpu().numpy()
        initial_soles.append(world[world[:,2] <= world[:,2].min() + 0.002])
    sole_points = np.concatenate(initial_soles)
    support_min = sole_points[:,:2].min(axis=0)
    support_max = sole_points[:,:2].max(axis=0)
    metadata = {
        "initial_center_of_mass_world": center_of_mass.tolist(),
        "initial_sole_xy_min": support_min.tolist(),
        "initial_sole_xy_max": support_max.tolist(),
        "com_projection_inside_sole_xy_bounds": bool(((center_of_mass[:2] >= support_min) & (center_of_mass[:2] <= support_max)).all()),
        "mode": "zero_actions_PD_holds_nominal_joint_angles",
        "nominal_joint_positions": base.robot.data.default_joint_pos[0, base._joint_ids].detach().cpu().tolist(),
        "standing_gravity_compensation_nm": base._nominal_effort[0].detach().cpu().tolist(),
        "usd_path": usd_path, "initial_pitch_deg": args.initial_pitch_deg,
        "physics_dt": base.physics_dt, "policy_dt": base.step_dt,
        "pd_stiffness": actuator.stiffness[0].detach().cpu().tolist(),
        "pd_damping": actuator.damping[0].detach().cpu().tolist(),
        "joint_names": base._joint_names,
        "body_names": base.robot.body_names,
        "masses_kg": masses.tolist(), "total_mass_kg": float(masses.sum()),
        "minimum_inertia_diagonal": float(inertia[:, [0, 4, 8]].min()),
        "foot_geometry": descriptions,
        "capture": "before automatic reset; geometry minimum is mesh vertices, not a collision manifold",
    }
    print("ZERO ACTION DIAGNOSTIC:", json.dumps(metadata), flush=True)
    samples = []
    actions = torch.zeros((base.num_envs, 6), device=base.device)
    with torch.inference_mode():
        for step in range(args.diagnostic_steps):
            if not simulation_app.is_running(): break
            env.step(actions)
            sample = base._diagnostic_last_state
            sample['step'] = step + 1
            sample['time_s'] = (step + 1) * base.step_dt
            samples.append(sample)
            if step < 6 or any(sample['termination'].values()) or (step + 1) % 120 == 0:
                print('ZERO STATE:', json.dumps(sample), flush=True)
    reasons = {name: sum(s['termination'][name] for s in samples)
               for name in ('height', 'tilt', 'knee', 'drift', 'timeout')}
    resets = [s for s in samples if any(s['termination'].values())]
    net = np.asarray([s['foot_net_forces'] for s in samples])
    filtered = np.asarray([s['foot_filtered_forces'] for s in samples])
    contact = np.asarray([s['foot_contact'] for s in samples])
    summary = {
        "steps": len(samples), "duration_s": len(samples)*base.step_dt,
        "resets": len(resets), "termination_counts": reasons,
        "first_reset_time_s": resets[0]['time_s'] if resets else None,
        "first_reset": resets[0] if resets else None,
        "height_min_max_m": [min(s['height'] for s in samples), max(s['height'] for s in samples)],
        "tilt_max_deg": max(s['tilt_deg'] for s in samples),
        "max_abs_joint_speed_rad_s": max(abs(v) for s in samples for v in s['joint_velocities']),
        "foot_contact_fraction": contact.mean(axis=0).tolist(),
        "both_feet_airborne_fraction": float((~contact.any(axis=1)).mean()),
        "max_net_filtered_force_difference_n": float(np.abs(net-filtered).max()),
        "foot_min_geometry_z_m": np.asarray([s['foot_geometry_min_z'] for s in samples]).min(axis=0).tolist(),
    }
    output = Path(args.diagnostic_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"metadata":metadata,"summary":summary,"samples":samples}, indent=2))
    print('ZERO SUMMARY:', json.dumps(summary), flush=True)
    print('Diagnostic report:', output, flush=True)
