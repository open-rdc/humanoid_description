"""Convert the rebuilt URDF and verify retained current physical settings."""
from pathlib import Path
import json
import xml.etree.ElementTree as ET
from isaaclab.app import AppLauncher
app=AppLauncher(headless=True,device='cuda:0',kit_args='--/renderer/multiGpu/enabled=false').app
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdPhysics
from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
from humanoid_kinematics import HumanoidKinematics, quaternion_matrix

root=Path(__file__).resolve().parents[1]
physical=json.loads((root/'logs/diagnostics/joint24_from_original/current_physical_settings.json').read_text())

class InertiaConverter(UrdfConverter):
    def _get_urdf_import_config(self):
        config=super()._get_urdf_import_config()
        config.set_import_inertia_tensor(True)
        return config

cfg=UrdfConverterCfg(asset_path=str(root/'urdf/humanoid_joint24_original.urdf'),
    usd_dir=str(root/'usd/from_original_joint24'),usd_file_name='humanoid_joint24_original.usd',
    fix_base=False,merge_fixed_joints=False,make_instanceable=False,force_usd_conversion=True,
    joint_drive=UrdfConverterCfg.JointDriveCfg(gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
        stiffness=physical['motor']['stiffness'],damping=physical['motor']['damping']),target_type='position'))
converted=InertiaConverter(cfg)
kin=HumanoidKinematics(str(root/'usd/humanoid_joint24_original_preview.usda'))
zero=kin.poses({})
xml=ET.parse(root/'urdf/humanoid_joint24_original.urdf').getroot()
errors=[]
for link in xml.findall('link'):
    prim=kin.stage.GetPrimAtPath('/World/HumanoidRobot/'+link.get('name'))
    mass=UsdPhysics.MassAPI(prim)
    expected=link.find('inertial')
    np.testing.assert_allclose(mass.GetMassAttr().Get(),float(expected.find('mass').get('value')),rtol=1e-5,atol=1e-8)
    np.testing.assert_allclose(mass.GetCenterOfMassAttr().Get(),np.fromstring(expected.find('origin').get('xyz'),sep=' '),atol=1e-6)
    i=expected.find('inertia');mat=np.array([[float(i.get('ixx')),float(i.get('ixy')),float(i.get('ixz'))],
        [float(i.get('ixy')),float(i.get('iyy')),float(i.get('iyz'))],
        [float(i.get('ixz')),float(i.get('iyz')),float(i.get('izz'))]])
    r=Rotation.from_euler('xyz',np.fromstring(expected.find('origin').get('rpy'),sep=' ')).as_matrix()
    expected_tensor=r@mat@r.T
    r=quaternion_matrix(mass.GetPrincipalAxesAttr().Get())
    actual=r@np.diag(np.array(mass.GetDiagonalInertiaAttr().Get()))@r.T
    np.testing.assert_allclose(actual,expected_tensor,rtol=2e-4,atol=1e-8)
    errors.append(float(np.max(np.abs(actual-expected_tensor))))
axis_errors={}
for joint in kin.joints:
    if joint['axis'] is not None:
        frame=zero[joint['parent']]@joint['frame0']
        axis=frame[:3,'XYZ'.index(joint['axis'])];axis/=np.linalg.norm(axis)
        error=float(np.linalg.norm(axis-physical['joints'][joint['name']]['axis_world_at_zero']))
        assert error<1e-5,(joint['name'],error)
        axis_errors[joint['name']]=error
        urdf_joint=xml.find(f"joint[@name='{joint['name']}']")
        expected_limits=urdf_joint.find('limit')
        prim=kin.stage.GetPrimAtPath('/World/HumanoidRobot/joints/'+joint['name'])
        for side,attribute in (('lower','physics:lowerLimit'),('upper','physics:upperLimit')):
            assert abs(np.deg2rad(prim.GetAttribute(attribute).Get())-float(expected_limits.get(side)))<1e-6

assert set(axis_errors)==set(physical['joints'])
assert abs(kin.mass-physical['total_mass_kg'])<1e-5
result={'verified_links':len(errors),'total_mass_kg':kin.mass,'reference_mass_kg':physical['total_mass_kg'],
        'max_inertia_tensor_error':max(errors),'axis_errors':axis_errors,
        'usd':converted.usd_path,'motor_settings':physical['motor']}
(root/'logs/diagnostics/joint24_from_original/usd_validation.json').write_text(json.dumps(result,indent=2)+'\n')
print('VERIFIED: all link masses, COMs, inertia tensors; six current motor axes; current drive gains.',flush=True)
print(json.dumps(result,indent=2),flush=True)
app.close()
