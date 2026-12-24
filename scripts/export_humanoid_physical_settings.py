"""Snapshot the current training model's mass properties and actuator settings."""
from pathlib import Path
import json
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True, device='cuda:0', kit_args='--/renderer/multiGpu/enabled=false').app
from pxr import Usd, UsdPhysics
import numpy as np
from humanoid_kinematics import quaternion_matrix, HumanoidKinematics
from gim8108_motor import create_gim8108_actuator, MOTOR_PROFILES
root = Path(__file__).resolve().parents[1]
source = root / 'usd/humanoid_6dof_stand.usda'
stage = Usd.Stage.Open(str(source))
links = {}
for prim in stage.Traverse():
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        mass = UsdPhysics.MassAPI(prim)
        rotation = quaternion_matrix(mass.GetPrincipalAxesAttr().Get())
        inertia = rotation @ np.diag(np.array(mass.GetDiagonalInertiaAttr().Get())) @ rotation.T
        links[prim.GetName()] = {'mass_kg': float(mass.GetMassAttr().Get()),
            'com_m': list(mass.GetCenterOfMassAttr().Get()), 'inertia_tensor': inertia.tolist()}
kin = HumanoidKinematics(str(source))
zero = kin.poses({})
joints = {}
for joint in kin.joints:
    if joint['axis'] is not None:
        frame = zero[joint['parent']] @ joint['frame0']
        prim = stage.GetPrimAtPath('/World/HumanoidRobot/joints/' + joint['name'])
        world_axis = frame[:3, 'XYZ'.index(joint['axis'])]
        world_axis /= np.linalg.norm(world_axis)
        joints[joint['name']] = {
            'axis_world_at_zero': world_axis.tolist(),
            'lower_rad': float(np.deg2rad(prim.GetAttribute('physics:lowerLimit').Get())),
            'upper_rad': float(np.deg2rad(prim.GetAttribute('physics:upperLimit').Get()))}
motor = create_gim8108_actuator(['.*'], 'GDS68')
settings = {'source_usd': str(source), 'links': links,
    'joints': joints, 'total_mass_kg': sum(link['mass_kg'] for link in links.values()),
    'motor': {'profile': 'GDS68', 'spec': MOTOR_PROFILES['GDS68'],
              'effort_limit_nm': motor.effort_limit, 'velocity_limit_rad_s': motor.velocity_limit,
              'stiffness': motor.stiffness, 'damping': motor.damping}}
output = root / 'logs/diagnostics/joint24_from_original/current_physical_settings.json'
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(settings, indent=2)+'\n')
print('PHYSICAL SETTINGS EXPORTED:', settings['total_mass_kg'], 'kg;', len(links), 'links', flush=True)
app.close()
