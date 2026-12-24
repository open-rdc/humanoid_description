"""Estimate knee extension by aligning hip-knee and knee-ankle in the hinge plane.

The ankle proxy is the fixed joint attaching RP_Calf_Foot, not its toe or mesh
center. This estimates leg alignment, not CAD stops or collision clearance.
Run via Isaac Sim Python, --apply to update the URDF and derived fixed USD.
"""
from pathlib import Path
import argparse
import json
import math
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--extension_offset_deg', type=float, default=0.0,
                        help='Posterior shift from geometric extension, in degrees; absolute, not cumulative.')
    args = parser.parse_args()
    if not math.isfinite(args.extension_offset_deg) or not -15 <= args.extension_offset_deg <= 15:
        parser.error('--extension_offset_deg must be finite and within [-15, 15]')
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, device='cuda:0',
                      kit_args='--/renderer/multiGpu/enabled=false').app
    import numpy as np
    from pxr import Usd, UsdPhysics
    from humanoid_kinematics import HumanoidKinematics

    root = Path(__file__).resolve().parents[1]
    kin = HumanoidKinematics(str(root / 'usd/humanoid_6dof_stand.usda'))
    poses = kin.poses({})
    joints = {j['name']: j for j in kin.joints}

    def frame(name):
        j = joints[name]
        return poses[j['parent']] @ j['frame0']

    report = {'method': 'Projected hip-to-knee and knee-to-foot-attachment alignment',
              'assumption': 'Foot attachment is an ankle proxy; provisional geometric estimate, not measured mechanical stops',
              'flexion_degrees': 90.0, 'extension_offset_deg': args.extension_offset_deg, 'knees': {}}
    for side in ('left', 'right'):
        name = f'{side}_leg_joint18'
        hinge = frame(name)
        axis = hinge[:3, 'XYZ'.index(joints[name]['axis'])]
        thigh = hinge[:3, 3] - frame(f'{side}_leg_joint2')[:3, 3]
        calf = frame(f'{side}_leg_joint26')[:3, 3] - hinge[:3, 3]
        thigh -= axis * np.dot(thigh, axis)
        calf -= axis * np.dot(calf, axis)
        thigh /= np.linalg.norm(thigh)
        calf /= np.linalg.norm(calf)
        extension = math.atan2(float(np.dot(axis, np.cross(calf, thigh))),
                               float(np.dot(calf, thigh)))
        # In this model positive knee rotation carries the lower leg backward
        # relative to the thigh, the natural flexion direction.
        tangent = np.cross(axis, thigh)
        if tangent[0] >= 0:
            raise ValueError(f'{name}: positive flexion is not backward; inspect axes')
        lower = extension + math.radians(args.extension_offset_deg)
        upper = lower + math.pi / 2
        rotated = (calf * math.cos(extension) + np.cross(axis, calf) * math.sin(extension))
        assert np.dot(rotated, thigh) > 1 - 1e-9
        joint = kin.stage.GetPrimAtPath('/World/HumanoidRobot/joints/' + name)
        report['knees'][name] = {
            'geometric_extension_rad': extension, 'extension_rad': lower,
            'lower_rad': lower, 'upper_rad': upper,
            'lower_deg': math.degrees(lower), 'upper_deg': math.degrees(upper),
            'previous_usd_limits_deg': [joint.GetAttribute('physics:lowerLimit').Get(),
                                        joint.GetAttribute('physics:upperLimit').Get()],
            'hip_m': frame(f'{side}_leg_joint2')[:3, 3].tolist(),
            'knee_m': hinge[:3, 3].tolist(),
            'ankle_proxy_m': frame(f'{side}_leg_joint26')[:3, 3].tolist(),
            'positive_rotation_is_flexion': True,
        }
    if args.apply:
        urdf = root / 'urdf/humanoid.urdf'
        text = urdf.read_text()
        for name, limits in report['knees'].items():
            pattern = rf'(<joint name="{name}" type="revolute">.*?<limit )lower="[^"]+" upper="[^"]+"'
            text, count = re.subn(pattern, lambda m: m[1] +
                f'lower="{limits["lower_rad"]:.12f}" upper="{limits["upper_rad"]:.12f}"', text, flags=re.S)
            assert count == 1, (name, count)
        fixed = Usd.Stage.Open(str(root / 'usd/humanoid_6dof_fixed.usd'))
        fixed.SetEditTarget(fixed.GetRootLayer())
        for name, limits in report['knees'].items():
            j = UsdPhysics.RevoluteJoint(fixed.GetPrimAtPath('/World/HumanoidRobot/joints/' + name))
            assert j
            j.GetLowerLimitAttr().Set(limits['lower_deg'])
            j.GetUpperLimitAttr().Set(limits['upper_deg'])
        urdf.write_text(text)
        fixed.GetRootLayer().Save()
        output = root / 'logs/diagnostics/knee_limits'
        output.mkdir(parents=True, exist_ok=True)
        (output / 'estimate.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)
    app.close()


if __name__ == '__main__':
    main()
