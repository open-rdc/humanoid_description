"""Replay diagnostic adding root pose before reset; do not alter policy or physics."""
from pathlib import Path
import runpy
import torch
ROOT=Path(__file__).resolve().parents[1]
ns=runpy.run_path(str(ROOT/'scripts/train_humanoid_6dof.py'),run_name='swing_comparison_environment')
cls=ns['Humanoid6DofEnv'];original=cls._get_dones

def capture_root(self):
    result=original(self)
    if ns['args_cli'].eval_report:
        data=self.robot.data
        for i,name in enumerate(('w','x','y','z')):self._eval_snapshot['root_quat_'+name]=data.root_quat_w[:,i].clone()
        for i,name in enumerate(('x','y','z')):self._eval_snapshot['root_position_'+name]=data.root_pos_w[:,i].clone()
    return result
cls._get_dones=capture_root
try:ns['main']()
finally:ns['simulation_app'].close()
