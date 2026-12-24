"""GUI-only knee direction check. Source USD/URDF and learned policies are untouched.

The full robot is posed with joint-tree forward kinematics. Physics is disabled:
this checks direction and visible range, not balance, collisions, or motor torque.
"""
import argparse
from pathlib import Path
import json
import math
import time

from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--original_urdf_model', action='store_true',
                    help='Use the independent model rebuilt from the first URDF commit.')
parser.add_argument('--pivot_joint', choices=('18', '24'), default='18',
                    help='Preview lower-leg rotation about joint18 or joint24 position; source unchanged.')
parser.add_argument('--motor_group', choices=('hip_roll','hip_pitch','knee'), default='hip_pitch')
parser.add_argument('--all_motors', action='store_true',
                    help='Select hip roll, hip pitch, or knee, one side at a time.')
parser.add_argument('--steps', type=int, default=0, help='Bounded smoke test; 0 runs until closed.')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import numpy as np
import omni.usd
import omni.ui as ui
from pxr import Gf, UsdGeom, UsdPhysics
import isaaclab.sim as sim_utils
from humanoid_kinematics import HumanoidKinematics, relocate_preview_pivot

root = Path(__file__).resolve().parents[1]
if args.original_urdf_model:
    usd = root / 'usd/humanoid_joint24_original_preview.usda'
    audit = json.loads((root / 'logs/diagnostics/joint24_from_original/build_report.json').read_text())
    report = {'knees': {name: {'extension_rad': values['lower_rad'], 'upper_rad': values['upper_rad']}
                        for name, values in audit['knee_changes'].items()}}
    nominal = {name: 0.0 for name in audit['controlled_joints']}
else:
    usd = root / 'usd/humanoid_6dof_stand.usda'
    report = json.loads((root / 'logs/diagnostics/knee_limits/estimate.json').read_text())
    nominal = json.loads((root / 'scripts/standing_task_pose.json').read_text())['joint_positions']
max_flexion_deg = float(audit['knee_span_deg']) if args.original_urdf_model else 90.0
kin = HumanoidKinematics(str(usd))
if args.original_urdf_model:
    for name in report['knees']:
        joint = kin.stage.GetPrimAtPath('/World/HumanoidRobot/joints/' + name)
        lower = joint.GetAttribute('physics:lowerLimit').Get()
        upper = joint.GetAttribute('physics:upperLimit').Get()
        if abs(lower) > 1e-5 or abs(upper - max_flexion_deg) > 1e-5:
            raise RuntimeError(f'{name}: expected imported limits 0..{max_flexion_deg:g} deg, got {lower}..{upper}')
    print(f'VERIFIED: imported knee limits are 0..{max_flexion_deg:g} degrees on both sides.', flush=True)

reference_angles = dict(nominal)
for name, knee in report['knees'].items():
    reference_angles[name] = knee['extension_rad']
reference_poses = kin.poses(reference_angles)
pivot_points = []
if args.original_urdf_model:
    for side in ('left', 'right'):
        pivot = next(j for j in kin.joints if j['name'] == f'{side}_leg_joint24')
        pivot_points.append((reference_poses[pivot['parent']] @ pivot['frame0'])[:3, 3])
elif args.pivot_joint == '24':
    for side in ('left', 'right'):
        pivot_points.append(relocate_preview_pivot(
            kin, f'{side}_leg_joint18', f'{side}_leg_joint24', reference_angles))
    for path, matrix in kin.poses(reference_angles).items():
        if not np.allclose(matrix, reference_poses[path], atol=1e-8):
            raise RuntimeError(f'Pivot relocation changed the reference pose: {path}')
    print('PIVOT VERIFIED: joint24 positions, unchanged hinge axes and reference pose.', flush=True)

stage = omni.usd.get_context().get_stage()
preview = UsdGeom.Xform.Define(stage, '/World/KneeDirectionPreview')
preview.GetPrim().GetReferences().AddReference(str(usd), '/World/HumanoidRobot')
preview.MakeMatrixXform().Set(Gf.Matrix4d(1).SetTranslate(Gf.Vec3d(0, 0, 0.55)))
ops = {}
for prim in stage.Traverse():
    if not str(prim.GetPath()).startswith('/World/KneeDirectionPreview'):
        continue
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Set(False)
    if prim.IsA(UsdPhysics.Joint):
        UsdPhysics.Joint(prim).GetJointEnabledAttr().Set(False)
for path in kin.bodies:
    target = path.replace('/World/HumanoidRobot', '/World/KneeDirectionPreview', 1)
    prim = stage.GetPrimAtPath(target)
    if not prim or str(prim.GetParent().GetPath()) != '/World/KneeDirectionPreview':
        raise RuntimeError(f'Unexpected rigid body hierarchy: {target}')
    ops[path] = UsdGeom.Xformable(prim).MakeMatrixXform()

plane = sim_utils.GroundPlaneCfg(color=(0.16, 0.18, 0.21))
plane.func('/World/ground', plane)
light = sim_utils.DomeLightCfg(intensity=2500, color=(0.95, 0.95, 1.0))
light.func('/World/light', light)
# User confirmed the physical front is model -X.
marker = sim_utils.SphereCfg(radius=0.025, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1, 0.1, 0.1)))
marker.func('/World/FrontMinusX', marker, translation=(-0.40, 0, 0.28))
for index, point in enumerate([] if args.all_motors else pivot_points):
    pivot_marker = sim_utils.SphereCfg(radius=0.013, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1, 0.65, 0.05)))
    pivot_marker.func(f'/World/Pivot24_{index}', pivot_marker,
                      translation=(float(point[0]), float(point[1]), float(point[2] + 0.55)))
from isaacsim.core.utils.viewports import set_camera_view
set_camera_view(eye=(0, -2.8, 0.75), target=(0, 0, 0.55))

if args.all_motors:
    from humanoid_motor_preview_controls import selected_joints, common_range, sweep_angle
    limits = {}
    for name in nominal:
        prim = kin.stage.GetPrimAtPath('/World/HumanoidRobot/joints/' + name)
        limits[name] = (float(prim.GetAttribute('physics:lowerLimit').Get()),
                        float(prim.GetAttribute('physics:upperLimit').Get()))
    state = {'group': args.motor_group, 'side': 'left', 'angle': None, 'start': time.monotonic()}
    def names_and_range():
        names = selected_joints(state['group'], state['side'])
        return names, common_range(limits, names)

    def select_group(group):
        state['group'] = group
        state['angle'] = 0.0
        state['start'] = time.monotonic()
        if group == 'hip_roll':
            set_camera_view(eye=(-2.8, 0, 0.75), target=(0, 0, 0.55))
        else:
            set_camera_view(eye=(0, -2.8, 0.75), target=(0, 0, 0.55))

    def select_side(side):
        state['side'] = side
        state['angle'] = 0.0
        state['start'] = time.monotonic()

    def choose_angle(position):
        _, (lo, hi) = names_and_range()
        state['angle'] = lo if position == 'min' else hi if position == 'max' else 0.0

    def start_sweep():
        state['angle'] = None
        state['start'] = time.monotonic()

    window = ui.Window('Six motor range check - visual only', width=620, height=300)
    with window.frame:
        with ui.VStack(spacing=6):
            ui.Label('Adopted joint24 model. Knee locked to its confirmed 0..70 deg range.')
            with ui.HStack():
                ui.Button('Hip roll (sideways)', clicked_fn=lambda: select_group('hip_roll'))
                ui.Button('Hip pitch (fore/aft)', clicked_fn=lambda: select_group('hip_pitch'))
                ui.Button('Knee', clicked_fn=lambda: select_group('knee'))
            with ui.HStack():
                ui.Button('LEFT', clicked_fn=lambda: select_side('left'))
                ui.Button('RIGHT', clicked_fn=lambda: select_side('right'))
                ui.Button('BOTH', clicked_fn=lambda: select_side('both'))
            joint_label = ui.Label('')
            range_label = ui.Label('')
            with ui.HStack():
                ui.Button('MIN angle', clicked_fn=lambda: choose_angle('min'))
                ui.Button('ZERO', clicked_fn=lambda: choose_angle('zero'))
                ui.Button('MAX angle', clicked_fn=lambda: choose_angle('max'))
                ui.Button('Slow sweep', clicked_fn=start_sweep)
            angle_label = ui.Label('')
            ui.Label('Unselected motors stay at URDF zero. Red sphere = FRONT (-X).')
            ui.Label('Kinematics only: does not test torque, balance, or collision.')
    window.visible = True
    window.setPosition(560, 320)
    count = 0
    while app.is_running():
        tick = time.monotonic()
        names, (lo, hi) = names_and_range()
        angle = state['angle']
        if angle is None:
            angle = sweep_angle(lo, hi, tick - state['start'])
        angle = min(hi, max(lo, angle))
        angles = dict(nominal)
        for name in names:
            angles[name] = math.radians(angle)
        for path, matrix in kin.poses(angles).items():
            ops[path].Set(Gf.Matrix4d(matrix.T.tolist()))
        joint_label.text = 'Selected: ' + ', '.join(names)
        range_label.text = f'Allowed range: {lo:.1f} to {hi:.1f} deg'
        angle_label.text = f'Joint angle: {angle:+.1f} deg | ' + ('SWEEP' if state['angle'] is None else 'HOLD')
        app.update()
        count += 1
        # Kit can restore its viewport/layout after the first update. Reassert
        # this tool's camera and panel during startup, then leave them editable.
        if count <= 60:
            window.visible = True
            window.setPosition(800, 110)
            window.focus()
            if count % 10 == 1:
                eye = (-2.8, 0, 0.75) if state['group'] == 'hip_roll' else (0, -2.8, 0.75)
                set_camera_view(eye=eye, target=(0, 0, 0.55))
        if count == 1:
            print('MOTOR PREVIEW READY: left/right hip roll, hip pitch and knee; bounds read from USD.', flush=True)
            print(f'MOTOR LIMITS (deg): {limits}', flush=True)
        if args.steps and count >= args.steps:
            break
        time.sleep(max(0, 1 / 30 - (time.monotonic() - tick)))
    app.close()
else:
    state = {'sign': 1, 'angle': None}
    def select_angle(value):
        state['angle'] = value

    def select_direction(value):
        state['sign'] = value

    window = ui.Window('Knee direction preview - NOT physics training', width=520, height=235)
    with window.frame:
        with ui.VStack(spacing=6):
            ui.Label('Source: FIRST URDF (c8149cc), joint24 axis.' if args.original_urdf_model else
                     f'Rotation center: joint{args.pivot_joint}. Training is stopped.')
            ui.Label('Red sphere = FRONT (-X), confirmed by user.')
            label = ui.Label('')
            if args.original_urdf_model:
                ui.Label(f'Knee joint coordinates: 0 to {max_flexion_deg:g} deg (original URDF zero).')
            else:
                with ui.HStack():
                    ui.Button('Previous GUI direction (-)', clicked_fn=lambda: select_direction(-1))
                    ui.Button('Flipped from last GUI (+)', clicked_fn=lambda: select_direction(1))
            with ui.HStack():
                for angle in (0, max_flexion_deg / 2, max_flexion_deg):
                    ui.Button(f'{angle:g} deg', clicked_fn=lambda a=angle: select_angle(a))
                ui.Button('Slow sweep', clicked_fn=lambda: select_angle(None))
            ui.Label('Orange spheres = joint24 pivot. Kinematics only; source unchanged.')

    window.visible = True
    window.setPosition(560, 320)
    start = time.monotonic()
    count = 0
    while app.is_running():
        tick = time.monotonic()
        flex = state['angle']
        if flex is None:
            flex = (max_flexion_deg / 2) * (1 - math.cos(2 * math.pi * (tick - start) / 8))
        angles = dict(nominal)
        values = []
        for name, knee in report['knees'].items():
            angles[name] = knee['extension_rad'] + state['sign'] * math.radians(flex)
            values.append(math.degrees(angles[name]))
        for path, matrix in kin.poses(angles).items():
            ops[path].Set(Gf.Matrix4d(matrix.T.tolist()))
        direction = (f'0..{max_flexion_deg:g} DEG' if args.original_urdf_model else
                     ('Previous GUI (-)' if state['sign'] < 0 else 'FLIPPED FROM LAST GUI (+)'))
        label.text = f'{direction}: relative flexion {flex:.1f} deg | model L/R {values[0]:.1f}, {values[1]:.1f} deg'
        app.update()
        count += 1
        if count == 1:
            print(f'PREVIEW READY: pivot=joint{args.pivot_joint}, original_urdf_model={args.original_urdf_model}; source unchanged; physics disabled.', flush=True)
        if args.steps and count >= args.steps:
            break
        time.sleep(max(0, 1 / 30 - (time.monotonic() - tick)))
    app.close()
