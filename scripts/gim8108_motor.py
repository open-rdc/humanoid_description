"""GIM8108-8 output-shaft limits.

The default GDS68 profile follows the specifications supplied by the user.
Alternative driver profiles are from the manufacturer page below.
Source: https://www.steadywin.cn/en/pd.jsp?fromColId=0&id=133
Speeds and torques are AFTER the 8:1 reducer: do not multiply by 8 again.
This is a continuous-torque-limited, linear torque-speed approximation, not
an identified BLDC/driver model. No thermal model or timed peak boost is used.
Voltage range, resistance, inductance, Kv and Kt are specification metadata;
Isaac Lab DCMotorCfg does not simulate electrical dynamics or consume them.
Rated speed is a reference operating point, not the no-load speed limit.
"""

import math


MOTOR_PROFILES = {
    "GDS68": {
        "voltage": 48,
        "voltage_range_v": (24.0, 56.0),
        "rated_torque": 7.5,
        "stall_torque": 22.0,
        "rated_rpm": 110.0,
        "max_rpm": 320.0,
        "phase_to_phase_resistance_ohm": 0.439,
        # User-specified unit is mH: 0.000403 mH = 4.03e-7 H.
        "phase_to_phase_inductance_mh": 0.000403,
        "speed_constant_rpm_per_v": 5.7,
        "torque_constant_nm_per_a": 1.00,
    },
    "GDZ468": {"voltage": 24, "rated_torque": 6.6, "stall_torque": 18.31,
               "rated_rpm": 196.0, "max_rpm": 308.0},
    "GDZ468H": {"voltage": 48, "rated_torque": 6.71, "stall_torque": 23.09,
                "rated_rpm": 256.0, "max_rpm": 290.0},
}


def create_gim8108_actuator(joint_names, driver="GDS68"):
    # Isaac Lab must be imported after AppLauncher starts Isaac Sim.
    from isaaclab.actuators import DCMotorCfg

    spec = MOTOR_PROFILES[driver]
    max_speed = spec["max_rpm"] * 2.0 * math.pi / 60.0
    print(
        f"GIM8108-8 / {driver} / {spec['voltage']} V: "
        f"continuous torque limit {spec['rated_torque']} N.m, "
        f"stall curve intercept {spec['stall_torque']} N.m, "
        f"maximum output speed {max_speed:.3f} rad/s", flush=True,
    )
    return DCMotorCfg(
        joint_names_expr=joint_names,
        effort_limit=spec["rated_torque"],
        effort_limit_sim=spec["rated_torque"],
        saturation_effort=spec["stall_torque"],
        velocity_limit=max_speed,
        velocity_limit_sim=max_speed,
        # Controller tuning, not motor datasheet values.
        stiffness=60.0,
        # D=2 caused discrete-time oscillations in the small-inertia joints.
        # D=0.2 is validated with 480 Hz explicit-actuator physics.
        damping=0.2,
    )
