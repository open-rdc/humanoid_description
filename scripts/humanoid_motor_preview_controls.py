"""Selection and bounded sweep for a six-motor visual range check."""
import math

GROUPS = {'hip_roll': 'hip_motor_joint2', 'hip_pitch': 'leg_joint2', 'knee': 'leg_joint18'}


def selected_joints(group, side):
    if group not in GROUPS or side not in ('left', 'right', 'both'):
        raise ValueError('Unknown motor group or side')
    sides = ('left', 'right') if side == 'both' else (side,)
    return [f'{name}_{GROUPS[group]}' for name in sides]


def common_range(limits, names):
    lower = max(limits[name][0] for name in names)
    upper = min(limits[name][1] for name in names)
    if not lower < upper:
        raise ValueError('Selected joints have no common range')
    return lower, upper


def sweep_angle(lower, upper, elapsed, period=8.0):
    """Traverse the full permitted range, starting at zero when it is valid."""
    if not lower < upper or period <= 0:
        raise ValueError('Invalid range or period')
    center = (lower + upper) / 2
    amplitude = (upper - lower) / 2
    start = min(upper, max(lower, 0.0))
    phase = math.asin(min(1.0, max(-1.0, (start - center) / amplitude)))
    return min(upper, max(lower, center + amplitude * math.sin(2 * math.pi * elapsed / period + phase)))
