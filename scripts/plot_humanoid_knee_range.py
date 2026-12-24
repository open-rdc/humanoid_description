"""Plot estimated knee range without interrupting Isaac Sim training.

Sagittal schematic from saved hip/knee/ankle-proxy geometry. The hinge is
projected to the sagittal plane; this is not a collision/torque simulation.
"""
from pathlib import Path
import io
import json
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Arc
from PIL import Image

root = Path(__file__).resolve().parents[1]
output = root / 'logs/diagnostics/knee_limits'
data = json.loads((output / 'estimate.json').read_text())['knees']['left_leg_joint18']
knee = np.array(data['knee_m'])[[0, 2]]
hip = np.array(data['hip_m'])[[0, 2]] - knee
calf = np.array(data['ankle_proxy_m'])[[0, 2]] - knee
extension = data['extension_rad']


def ankle(flexion):
    q = extension + math.radians(flexion)
    return np.array([[math.cos(q), math.sin(q)], [-math.sin(q), math.cos(q)]]) @ calf


def setup(ax):
    ax.set_aspect('equal')
    ax.set_xlim(-0.17, 0.14)
    ax.set_ylim(-0.18, 0.19)
    ax.axis('off')
    ax.plot([hip[0], 0], [hip[1], 0], color='#53687e', lw=9, solid_capstyle='round')
    arc = np.array([ankle(a) for a in np.linspace(0, 90, 100)])
    ax.plot(arc[:, 0], arc[:, 1], '--', color='#83a8a0', lw=1.5)
    ax.scatter(*hip, s=85, color='#53687e', zorder=4)
    ax.text(hip[0] - .012, hip[1] + .018, 'Hip', fontsize=10)
    ax.text(.013, .012, 'Knee motor', fontsize=10)
    ax.annotate('Front', xy=(-.14, .165), xytext=(-.065, .165), fontsize=9,
                arrowprops={'arrowstyle': '->', 'color': '#53687e'}, va='center')


fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), facecolor='white')
for ax, angle in zip(axes, (0, 45, 90)):
    setup(ax)
    p = ankle(angle)
    ax.plot([0, p[0]], [0, p[1]], color='#159a8c', lw=9, solid_capstyle='round')
    ax.scatter(0, 0, s=150, color='#e9a23b', edgecolor='white', zorder=5)
    ax.scatter(*p, s=70, color='#159a8c', zorder=4)
    ax.set_title(f'{angle} deg flexion\nJoint angle {data["lower_deg"] + angle:+.1f} deg', fontsize=13)
fig.suptitle('Existing knee limits (before direction correction)', fontsize=16, y=.98)
fig.text(.5,.025,'Geometric estimate, sagittal view. Foot attachment used as ankle proxy; no collision or torque simulation.',ha='center',fontsize=9,color='#53687e')
fig.tight_layout(rect=(0,.06,1,.88))
fig.savefig(output/'range.png',dpi=160)
plt.close(fig)

fig,ax=plt.subplots(figsize=(5,5),facecolor='white');setup(ax)
line,=ax.plot([],[],color='#159a8c',lw=9,solid_capstyle='round')
point,=ax.plot([],[],'o',color='#159a8c',markersize=9)
ax.scatter(0,0,s=150,color='#e9a23b',edgecolor='white',zorder=5)
title=ax.set_title('',fontsize=13)
fig.text(.5,.025,'Existing range, before knee-direction correction.',ha='center',fontsize=10)
fig.tight_layout(rect=(0,.05,1,.93))
frames=[]
for t in np.linspace(0,2*math.pi,60,endpoint=False):
    angle=45*(1-math.cos(t));p=ankle(angle)
    line.set_data([0,p[0]],[0,p[1]]);point.set_data([p[0]],[p[1]])
    title.set_text(f'Knee flexion: {angle:.0f} / 90 deg\nJoint angle: {data["lower_deg"]+angle:+.1f} deg')
    buf=io.BytesIO();fig.savefig(buf,format='png',dpi=100)
    buf.seek(0);frames.append(Image.open(buf).convert('RGB'))
frames[0].save(output/'range.gif',save_all=True,append_images=frames[1:],duration=65,loop=0)
plt.close(fig)
print(output/'range.png');print(output/'range.gif')
