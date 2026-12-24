"""Display selected motors of the adopted joint24 model, within USD limits."""
from pathlib import Path
import runpy
import sys

if __name__ == '__main__':
    sys.argv.extend(['--all_motors', '--original_urdf_model', '--pivot_joint', '24'])
    runpy.run_path(str(Path(__file__).with_name('preview_humanoid_knee_direction.py')), run_name='__main__')
