"""Place nominal-pose foot collision geometry just above the ground."""

import math
import numpy as np


def pitch_contact_height(points_in_waist, pitch_deg, clearance=0.001):
    """Return waist height and scalar-first quaternion for a global Y tilt.

    This tilts the whole articulation, not a separate torso joint. Joint angles
    must match the nominal joint pose used to collect the foot vertices.
    """
    points = np.asarray(points_in_waist, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Expected finite foot collision vertices with shape (N, 3)")
    if clearance < 0 or not math.isfinite(pitch_deg):
        raise ValueError("Invalid pitch or ground clearance")
    angle = math.radians(pitch_deg)
    rotated_z = -math.sin(angle) * points[:, 0] + math.cos(angle) * points[:, 2]
    height = clearance - float(rotated_z.min())
    return height, (math.cos(angle / 2), 0.0, math.sin(angle / 2), 0.0)


def grounded_pose_from_usd(usd_path, pitch_deg=0.0, clearance=0.001, joint_positions=None):
    # Nonzero nominal angles require forward kinematics, rather than the USD's
    # authored zero-angle mesh transforms.
    if joint_positions and any(abs(value) > 1e-12 for value in joint_positions.values()):
        from humanoid_kinematics import HumanoidKinematics
        _, _, feet = HumanoidKinematics(usd_path).evaluate(joint_positions)
        return pitch_contact_height(np.concatenate(feet), pitch_deg, clearance)
    # Call only after AppLauncher: pxr libraries are provided by Isaac Sim.
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(usd_path)
    if stage is None:
        raise FileNotFoundError(usd_path)
    waist = stage.GetPrimAtPath("/World/HumanoidRobot/waist_link")
    if not waist:
        raise ValueError("waist_link not found in USD")
    cache = UsdGeom.XformCache()
    inverse_waist = cache.GetLocalToWorldTransform(waist).GetInverse()
    all_points = []
    for name in ("RP_Calf_Foot", "RP_Calf_Foot2"):
        foot = stage.GetPrimAtPath(f"/World/HumanoidRobot/{name}")
        if not foot:
            raise ValueError(f"Foot not found in USD: {name}")
        foot_points = []
        for prim in Usd.PrimRange(foot, Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdGeom.Mesh) and "/collisions/" in str(prim.GetPath()):
                points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
                transform = np.asarray(cache.GetLocalToWorldTransform(prim) * inverse_waist)
                foot_points.append(points @ transform[:3, :3] + transform[3, :3])
        if not foot_points:
            raise ValueError(f"No collision mesh vertices found for {name}")
        all_points.extend(foot_points)
    return pitch_contact_height(np.concatenate(all_points), pitch_deg, clearance)
