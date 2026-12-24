"""Rebuild from the first URDF commit; relocate the knee hinge to joint24.

Only coordinate-frame origins on the calf link are changed to retain the
original assembled visual/collision/inertial geometry. Current motor axes, masses and inertia tensors are copied from the existing training model.
The old working URDF/USD are not read or modified.
"""
from pathlib import Path
import copy
import json
import math
import subprocess
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
KNEE_MIN_DEG = -10.0
KNEE_MAX_DEG = 70.0
HIP_ROLL_MIN_DEG = -40.0
CONTROLLED = ['left_hip_motor_joint2', 'right_hip_motor_joint2', 'left_leg_joint2',
              'right_leg_joint2', 'left_leg_joint18', 'right_leg_joint18']


def git_text(revision):
    return subprocess.check_output(['git', 'show', revision + ':urdf/humanoid.urdf'], cwd=ROOT).decode()


def origin(element):
    item = element.find('origin')
    m = np.eye(4)
    if item is not None:
        m[:3, 3] = np.fromstring(item.get('xyz', '0 0 0'), sep=' ')
        m[:3, :3] = Rotation.from_euler('xyz', np.fromstring(item.get('rpy', '0 0 0'), sep=' ')).as_matrix()
    return m


def set_origin(element, matrix):
    item = element.find('origin')
    if item is None:
        item = ET.SubElement(element, 'origin')
    item.set('xyz', ' '.join(f'{v:.14g}' for v in matrix[:3, 3]))
    item.set('rpy', ' '.join(f'{v:.14g}' for v in Rotation.from_matrix(matrix[:3, :3]).as_euler('xyz')))


def poses(robot, angles=None):
    angles = angles or {}
    joints = list(robot.findall('joint'))
    children = {j.find('child').get('link') for j in joints}
    roots = [l.get('name') for l in robot.findall('link') if l.get('name') not in children]
    assert len(roots) == 1
    result = {roots[0]: np.eye(4)}
    while joints:
        pending = []
        for joint in joints:
            parent = joint.find('parent').get('link')
            child = joint.find('child').get('link')
            if parent not in result:
                pending.append(joint)
                continue
            rotation = np.eye(4)
            if joint.get('type') in ('revolute', 'continuous'):
                axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
                rotation[:3, :3] = Rotation.from_rotvec(axis / np.linalg.norm(axis) * angles.get(joint.get('name'), 0)).as_matrix()
            result[child] = result[parent] @ origin(joint) @ rotation
        assert len(pending) < len(joints), 'Disconnected joint tree'
        joints = pending
    return result


def world_elements(robot, pose):
    result = {}
    for link in robot.findall('link'):
        for tag in ('visual', 'collision', 'inertial'):
            for index, item in enumerate(link.findall(tag)):
                result[(link.get('name'), tag, index)] = pose[link.get('name')] @ origin(item)
    return result


def rebase_revolute_zero(robot, name, offset, upper_rad=math.pi / 2, lower_rad=0.0):
    """Make new q=0 equivalent to old q=offset, without moving the hinge axis."""
    joint = robot.find(f"joint[@name='{name}']")
    if joint is None or joint.get('type') != 'revolute':
        raise ValueError('Expected a revolute joint')
    axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
    axis /= np.linalg.norm(axis)
    rotation = np.eye(4)
    rotation[:3,:3] = Rotation.from_rotvec(axis * offset).as_matrix()
    set_origin(joint, origin(joint) @ rotation)
    limits = joint.find('limit')
    limits.set('lower', f'{lower_rad:.16g}')
    limits.set('upper', f'{upper_rad:.16g}')


def main():
    initial = git_text('c8149cc')
    first = ET.fromstring(initial)
    renamed = ET.fromstring(git_text('73368b2'))
    # Use only the mechanical-neutral name/path fixes from the next commit.
    assert len(first.findall('link')) == len(renamed.findall('link'))
    names = {a.get('name'): b.get('name') for a, b in zip(first.findall('link'), renamed.findall('link'))}
    mesh_map = {a.get('filename'): b.get('filename') for a, b in zip(first.iter('mesh'), renamed.iter('mesh'))}
    for link in first.findall('link'):
        link.set('name', names[link.get('name')])
    for joint in first.findall('joint'):
        for tag in ('parent', 'child'):
            e = joint.find(tag); e.set('link', names[e.get('link')])
    for mesh in first.iter('mesh'):
        filename = Path(mesh_map[mesh.get('filename')]).name
        assert (ROOT / 'meshes' / filename).is_file(), filename
        mesh.set('filename', '../meshes/' + filename)
    physical = json.loads((ROOT / 'logs/diagnostics/joint24_from_original/current_physical_settings.json').read_text())
    for link in first.findall('link'):
        values = physical['links'][link.get('name')]
        inertial = link.find('inertial')
        if inertial is None:inertial = ET.SubElement(link, 'inertial')
        com = np.eye(4); com[:3, 3] = values['com_m']; set_origin(inertial, com)
        mass = inertial.find('mass')
        if mass is None:mass = ET.SubElement(inertial, 'mass')
        mass.set('value', f"{values['mass_kg']:.14g}")
        tensor = inertial.find('inertia')
        if tensor is None:tensor = ET.SubElement(inertial, 'inertia')
        matrix = np.array(values['inertia_tensor'])
        for key, i, j in (('ixx',0,0),('iyy',1,1),('izz',2,2),('ixy',0,1),('ixz',0,2),('iyz',1,2)):
            tensor.set(key, f'{matrix[i,j]:.14g}')
    initial_poses = poses(first)
    for joint in first.findall('joint'):
        name = joint.get('name')
        if name in CONTROLLED:
            current = physical['joints'][name]
            frame = initial_poses[joint.find('parent').get('link')] @ origin(joint)
            local_axis = frame[:3,:3].T @ np.array(current['axis_world_at_zero'])
            joint.find('axis').set('xyz', ' '.join(f'{value:.14g}' for value in local_axis))
            limit = joint.find('limit')
            for key in ('lower', 'upper'):limit.set(key, f"{current[key + '_rad']:.14g}")
            if name in ('left_hip_motor_joint2', 'right_hip_motor_joint2'):
                limit.set('lower', f'{math.radians(HIP_ROLL_MIN_DEG):.16g}')
            limit.set('effort', str(physical['motor']['effort_limit_nm']))
            limit.set('velocity', str(physical['motor']['velocity_limit_rad_s']))
    before = copy.deepcopy(first)
    before_poses = poses(before)
    before_geometry = world_elements(before, before_poses)
    joints = {j.get('name'): j for j in first.findall('joint')}
    links = {l.get('name'): l for l in first.findall('link')}
    changes = {}
    for side in ('left', 'right'):
        hinge = joints[f'{side}_leg_joint18']
        pivot = joints[f'{side}_leg_joint24']
        child = hinge.find('child').get('link')
        parent = hinge.find('parent').get('link')
        pivot_parent = pivot.find('parent').get('link')
        world_pivot = before_poses[pivot_parent] @ origin(pivot)
        world_axis = np.array(physical['joints'][hinge.get('name')]['axis_world_at_zero'])
        previous = origin(hinge)
        relocated = previous.copy()
        relocated[:3, 3] = (np.linalg.inv(before_poses[parent]) @ world_pivot)[:3, 3]
        # Reframe the calf link, all its geometry/inertia origins and its outgoing
        # joints together. No visual/collision or physical COM moves at CAD zero.
        delta = np.linalg.inv(relocated) @ previous
        for tag in ('visual', 'collision', 'inertial'):
            for item in links[child].findall(tag):
                set_origin(item, delta @ origin(item))
        for outgoing in joints.values():
            if outgoing.find('parent').get('link') == child:
                set_origin(outgoing, delta @ origin(outgoing))
        set_origin(hinge, relocated)
        local_axis = (before_poses[parent][:3, :3] @ relocated[:3, :3]).T @ world_axis
        local_axis /= np.linalg.norm(local_axis)
        hinge.find('axis').set('xyz', ' '.join(f'{v:.14g}' for v in local_axis))
        changes[hinge.get('name')] = {'pivot_joint': pivot.get('name'), 'origin_parent_m': relocated[:3, 3].tolist(),
            'previous_origin_parent_m': previous[:3, 3].tolist(), 'axis_local': local_axis.tolist(),
            'axis_world_at_zero': world_axis.tolist(), 'pivot_world_at_zero_m': world_pivot[:3, 3].tolist()}
    # Maintain the user's six-actuator design. joint24 itself remains the fixed
    # pin connection; the existing knee actuator name drives the relocated hinge.
    for name, joint in joints.items():
        if name not in CONTROLLED:
            joint.set('type', 'fixed')
            for tag in ('axis', 'limit', 'dynamics', 'mimic'):
                for item in joint.findall(tag):joint.remove(item)
    after_poses = poses(first)
    after_geometry = world_elements(first, after_poses)
    error = max(float(np.max(np.abs(matrix - after_geometry[key]))) for key, matrix in before_geometry.items())
    assert error < 1e-10, error
    # Retain current numeric joint limits and axis directions; moving the
    # center must not silently redefine the user's zero or knee direction.
    for side in ('left', 'right'):
        name = f'{side}_leg_joint18'; hinge = joints[name]
        frame = after_poses[hinge.find('parent').get('link')] @ origin(hinge)
        current = physical['joints'][name]
        lower, upper = current['lower_rad'], current['upper_rad']
        changes[name].update(lower_rad=lower, upper_rad=upper)
        for q in (lower, (lower + upper) / 2, upper):
            moved = poses(first, {name: q})
            pin = joints[f'{side}_leg_joint24']
            pin_world = moved[pin.find('parent').get('link')] @ origin(pin)
            np.testing.assert_allclose(pin_world[:3, 3], frame[:3, 3], atol=1e-10)
    axis_errors = {}
    for name in CONTROLLED:
        joint = joints[name]
        world = after_poses[joint.find('parent').get('link')] @ origin(joint)
        axis = world[:3,:3] @ np.fromstring(joint.find('axis').get('xyz'), sep=' ')
        error_axis = float(np.linalg.norm(axis - physical['joints'][name]['axis_world_at_zero']))
        assert error_axis < 1e-10, (name, error_axis)
        axis_errors[name] = error_axis
    pre_rebase = copy.deepcopy(first)
    offsets = {}
    for name, change in changes.items():
        offsets[name] = 0.0
        change['previous_lower_rad'] = change['lower_rad']
        change['previous_upper_rad'] = change['upper_rad']
        change['zero_offset_rad'] = 0.0
        # Keep the source URDF's joint origin rotation: only set limits -10..70.
        rebase_revolute_zero(first, name, 0.0, math.radians(KNEE_MAX_DEG), math.radians(KNEE_MIN_DEG))
        change['lower_rad'] = math.radians(KNEE_MIN_DEG)
        change['upper_rad'] = math.radians(KNEE_MAX_DEG)
    equivalent_error = 0.0
    for left, right in ((0,0), (math.pi/4,math.pi/4), (math.pi/2,math.pi/2), (math.pi/4,0), (0,math.pi/2)):
        new_angles = dict(zip(changes, (left, right)))
        old_angles = {name: angle + offsets[name] for name, angle in new_angles.items()}
        old_world = world_elements(pre_rebase, poses(pre_rebase, old_angles))
        new_world = world_elements(first, poses(first, new_angles))
        for key, value in old_world.items():
            equivalent_error = max(equivalent_error, float(np.max(np.abs(value - new_world[key]))))
    assert equivalent_error < 1e-10, equivalent_error
    output = ROOT / 'urdf/humanoid_joint24_original.urdf'
    ET.indent(first, space='  ')
    ET.ElementTree(first).write(output, encoding='utf-8', xml_declaration=True)
    audit = ROOT / 'logs/diagnostics/joint24_from_original'; audit.mkdir(parents=True, exist_ok=True)
    (audit / 'humanoid_initial_c8149cc.urdf').write_text(initial)
    report = {'source_commit': 'c8149cc', 'source_path': 'urdf/humanoid.urdf',
        'output_urdf': str(output), 'controlled_joints': CONTROLLED,
        'preserved': 'original link/joint structure and assembled geometry; original URDF zero pose and joint-origin rotations; current mass, COM, inertia, motor axes and GIM8108-8 settings; knee limits set to -10..70 degrees',
        'physical_settings_source': physical['source_usd'], 'motor': physical['motor'],
        'axis_errors_vs_current_model': axis_errors,
        'max_pre_rebase_cad_pose_transform_error': error,
        'max_rebase_equivalent_pose_error': equivalent_error,
        'zero_definition': 'original source URDF q=0 pose, no angular offset; joint24 pivot position and current axis directions retained', 'knee_changes': changes,
        'mass_kg': sum(float(l.find('inertial/mass').get('value')) for l in first.findall('link') if l.find('inertial/mass') is not None),
        'hip_roll_min_deg': HIP_ROLL_MIN_DEG,
        'front_axis': '+X', 'extension_offset_deg': 0, 'knee_span_deg': KNEE_MAX_DEG, 'knee_min_deg': KNEE_MIN_DEG,
        'reference_total_mass_kg': physical['total_mass_kg']}
    (audit / 'build_report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':main()
