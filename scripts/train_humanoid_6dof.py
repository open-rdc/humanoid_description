from __future__ import annotations

import argparse
import os
import time
import math
import json
from pathlib import Path
from datetime import datetime
from collections.abc import Sequence

import torch

from isaaclab.app import AppLauncher


# =============================================================================
# コマンドライン引数
# =============================================================================

parser = argparse.ArgumentParser(
    description="Train 6DOF humanoid with PPO."
)

parser.add_argument(
    "--num_envs",
    type=int,
    default=32,
    help="Number of parallel environments.",
)

parser.add_argument(
    "--max_iterations",
    type=int,
    default=1500,
    help="Total PPO iteration target, including any resumed iterations.",
)

parser.add_argument("--task", choices=("stand", "walk", "march", "g1"), default="stand",
                    help="Train quiet standing first; walking remains available explicitly.")
parser.add_argument("--g1_profile", choices=("baseline", "progress", "contact", "stride", "balance", "exchange", "phase", "landing", "lift", "grip", "settle", "grounded", "advance", "catch", "transfer", "steady", "handoff", "compact", "loadshift", "twostep", "fourstep", "sustain"), default=None,
                    help="Baseline G1 reference or progress-oriented walking trial.")
parser.add_argument("--forward_axis", choices=("+X", "-X"), default=None,
                    help="G1 forward direction; new training defaults +X, replay restores checkpoint direction.")
parser.add_argument("--landing_states_file", type=str, default=None, help="Real first-landing state bank for the separate landing task.")
parser.add_argument("--usd_path", type=str, default=None, help="Override robot USD while preserving the selected task.")
parser.add_argument("--stance_file", type=str, default=None,
                    help="JSON nominal standing joint angles; used for reset and PD targets.")
parser.add_argument("--hip_pitch_action_scale", type=float, default=None,
                    help="Override residual position amplitude (rad) for left/right leg_joint2 only.")
parser.add_argument("--initial_pitch_deg", type=float, default=0.0,
                    help="Initial whole-robot forward lean in degrees (-5 to 5); default 0.")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--log_dir", type=str, default=None)
parser.add_argument("--fixed_camera",action="store_true",help="Use a fixed side camera for replay (+X is screen right).")
parser.add_argument("--play_debug", action="store_true", help="Print playback state every 120 steps.")
parser.add_argument("--diagnose", action="store_true", help="Run zero-action physics checks without learning.")
parser.add_argument("--diagnostic_steps", type=int, default=600)
parser.add_argument("--diagnostic_output", type=str, default="/tmp/humanoid_zero_diagnostics.json")
parser.add_argument("--diagnostic_physics_hz", type=int, default=480)
parser.add_argument("--diagnostic_kp", type=float, default=None)
parser.add_argument("--diagnostic_kd", type=float, default=None)
parser.add_argument("--play", action="store_true", help="Replay a trained policy without learning.")
parser.add_argument("--resume_checkpoint", type=str, default=None,
                    help="Resume this same task/pose/model; --max_iterations is the total target.")
parser.add_argument("--recovery_refine", action="store_true", help="v35 pose15 practice with unchanged v34 reward.")
parser.add_argument("--speed_refine", action="store_true", help="v34 speed reward x1.15 with v33 mechanics and PPO settings.")
parser.add_argument("--stability_refine", action="store_true", help="v33 lower LR continuation from v32 with120s horizons.")
parser.add_argument("--conservative_refine", action="store_true", help="v32 fixed small PPO updates and v30 actor/critic initialization.")
parser.add_argument("--line_refine_walk", action="store_true", help="v31 modest line cost refinement over v30.")
parser.add_argument("--pace_walk", action="store_true", help="v30 COM speed tracking and damped recenter reward targets.")
parser.add_argument("--recenter_walk", action="store_true", help="v29 inward velocity/heading targets and non-saturating line offset cost.")
parser.add_argument("--robust_walk", action="store_true", help="v28: mild reset/material variation and longer same-speed continuation.")
parser.add_argument("--track_line", action="store_true", help="v27 line/heading observations and loaded slip cost; restores from saved config.")
parser.add_argument("--straight_walk", action="store_true", help="Opt-in v26 straight forward reward; saved and restored for replay.")
parser.add_argument("--sustain_curriculum", action="store_true", help="New sustain run: 500 updates each at 8,12,20 seconds; 1500 total.")
parser.add_argument("--initialize_actor",type=str,default=None,help="Initialize grip/settle actor; fresh critic, optimizer and iteration count.")
parser.add_argument("--checkpoint", type=str, default=None, help="Model path; defaults to the latest run's highest iteration.")
parser.add_argument("--eval_ignore_drift", action="store_true",
                    help="Diagnostic replay only: observe what happens beyond the drift cutoff.")
parser.add_argument("--eval_report", type=str, default=None,
                    help="Save pre-reset standing evaluation metrics during bounded replay.")
parser.add_argument("--play_steps", type=int, default=0, help="Stop playback after this many steps; 0 plays until the window closes.")
parser.add_argument(
    "--motor_driver", choices=("GDS68", "GDZ468", "GDZ468H"), default="GDS68",
    help="GIM8108-8 driver/supply profile (default: GDS68, 48 V).",
)
AppLauncher.add_app_launcher_args(parser)

args_cli = parser.parse_args()
if args_cli.task == "g1":
    from humanoid_g1_frames import resolve_g1_settings
    saved_checkpoint = args_cli.checkpoint or args_cli.resume_checkpoint
    config_path = Path(saved_checkpoint).expanduser().resolve().parent / 'task_config.json' if saved_checkpoint else None
    saved_config = json.loads(config_path.read_text()) if config_path and config_path.is_file() else {}
    args_cli.recovery_refine = args_cli.recovery_refine or saved_config.get("recovery_refine",False)
    args_cli.speed_refine = args_cli.speed_refine or args_cli.recovery_refine or saved_config.get("speed_refine",False)
    args_cli.stability_refine = args_cli.stability_refine or args_cli.speed_refine or saved_config.get("stability_refine",False)
    args_cli.conservative_refine = args_cli.conservative_refine or args_cli.stability_refine or saved_config.get("conservative_refine",False)
    args_cli.line_refine_walk = args_cli.line_refine_walk or args_cli.conservative_refine or saved_config.get("line_refine_walk",False)
    args_cli.pace_walk = args_cli.pace_walk or args_cli.line_refine_walk or saved_config.get("pace_walk",False)
    args_cli.recenter_walk = args_cli.recenter_walk or args_cli.pace_walk or saved_config.get("recenter_walk",False)
    args_cli.robust_walk = args_cli.robust_walk or args_cli.recenter_walk or saved_config.get("robust_walk",False)
    args_cli.track_line = args_cli.track_line or args_cli.robust_walk or saved_config.get("track_line",False)
    args_cli.straight_walk = args_cli.straight_walk or args_cli.track_line or saved_config.get("straight_walk",False)
    args_cli.g1_profile, args_cli.forward_axis, experiment_name = resolve_g1_settings(
        args_cli.g1_profile, args_cli.forward_axis, saved_config, bool(saved_checkpoint))
    experiment = Path(__file__).resolve().parents[1] / 'experiments' / experiment_name
    if args_cli.g1_profile in ('landing','lift','grip','settle','grounded','advance','catch','transfer','steady','handoff','compact','loadshift','twostep','fourstep','sustain') and args_cli.landing_states_file is None:
        args_cli.landing_states_file = saved_config.get('landing_states_file', str(experiment/'landing_states.json'))
    if args_cli.usd_path is None:
        if saved_checkpoint:
            args_cli.usd_path = saved_config.get('model_usd', str(experiment / "model/usd/humanoid_joint24_original_preview.usda"))
        else:
            model_root = Path(__file__).resolve().parents[1] / 'models'
            active_model = json.loads((model_root / 'ACTIVE_MODEL.json').read_text())
            args_cli.usd_path = str(model_root / active_model['snapshot'] / 'usd/humanoid_joint24_original_preview.usda')
    if args_cli.stance_file is None:
        args_cli.stance_file = str(experiment / "stance.json")
if args_cli.stance_file is None:
    args_cli.stance_file = str(Path(__file__).with_name("standing_task_pose.json" if args_cli.task in ("stand", "march") else "standing_pose.json"))
if args_cli.log_dir is None:
    args_cli.log_dir = str(Path(__file__).resolve().parents[1] / "logs/rsl_rl" /
                          {"stand": "humanoid_6dof_stand_v2", "walk": "humanoid_6dof_walk_v4", "march": "humanoid_6dof_march_v1", "g1": ("humanoid_6dof_" + experiment_name) if args_cli.task == "g1" else "humanoid_6dof_g1_walk_v1"}[args_cli.task])
if args_cli.resume_checkpoint and (args_cli.play or args_cli.diagnose):
    parser.error("--resume_checkpoint is only for training")
if args_cli.initialize_actor and args_cli.g1_profile=='loadshift':
    parser.error('loadshift uses a fresh actor; use --resume_checkpoint only for its own runs')
if args_cli.initialize_actor and (args_cli.play or args_cli.diagnose or args_cli.resume_checkpoint or args_cli.g1_profile not in ('grip','settle','advance','catch','transfer','steady','handoff','compact','loadshift','twostep','fourstep','sustain')):
    parser.error('--initialize_actor is only for new grip/settle training, without --resume_checkpoint')
if args_cli.pace_walk and (args_cli.task!='g1' or args_cli.g1_profile!='sustain'):
    parser.error('--pace_walk requires --task g1 --g1_profile sustain')
if args_cli.recenter_walk and (args_cli.task!='g1' or args_cli.g1_profile!='sustain'):
    parser.error('--recenter_walk requires --task g1 --g1_profile sustain')
if args_cli.robust_walk and (args_cli.task!='g1' or args_cli.g1_profile!='sustain'):
    parser.error('--robust_walk requires --task g1 --g1_profile sustain')
if args_cli.straight_walk and (args_cli.task!='g1' or args_cli.g1_profile!='sustain'):
    parser.error('--straight_walk requires --task g1 --g1_profile sustain')
if args_cli.sustain_curriculum and (args_cli.g1_profile!='sustain' or not args_cli.initialize_actor or args_cli.resume_checkpoint or args_cli.play or args_cli.diagnose or args_cli.max_iterations!=1500):
    parser.error('--sustain_curriculum requires sustain, --initialize_actor, and 1500 new training updates')
if args_cli.num_envs < 1 or args_cli.max_iterations < 1:
    parser.error("--num_envs and --max_iterations must be positive")
if args_cli.diagnostic_steps < 1:
    parser.error("--diagnostic_steps must be positive")
if args_cli.diagnostic_physics_hz < 60 or args_cli.diagnostic_physics_hz % 60:
    parser.error("--diagnostic_physics_hz must be a positive multiple of 60")
if args_cli.eval_ignore_drift and not args_cli.eval_report:
    parser.error("--eval_ignore_drift requires bounded --eval_report playback")
if args_cli.eval_report and (not args_cli.play or args_cli.play_steps < 1 or args_cli.num_envs != 1 or args_cli.task not in ("stand", "g1")):
    parser.error("--eval_report requires --play, --task stand/g1, --num_envs 1 and positive --play_steps")
if args_cli.eval_ignore_drift and args_cli.task != 'stand':
    parser.error('--eval_ignore_drift is only for the standing diagnostic')
if args_cli.play_steps < 0:
    parser.error("--play_steps must be non-negative")
if args_cli.hip_pitch_action_scale is not None and not 0.0 < args_cli.hip_pitch_action_scale <= 1.0:
    parser.error("--hip_pitch_action_scale must be in (0, 1] radians")
if not -5.0 <= args_cli.initial_pitch_deg <= 5.0:
    parser.error("--initial_pitch_deg must be between -5 and 5")


# =============================================================================
# Isaac Sim 起動
# =============================================================================

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


# =============================================================================
# Isaac Lab / RSL-RL
# =============================================================================

import isaaclab.sim as sim_utils

from gim8108_motor import create_gim8108_actuator
from humanoid_start_pose import grounded_pose_from_usd
from humanoid_walk_rewards import planar_heading, landing_terms, knee_swing_terms
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.utils import get_first_matching_child_prim
from isaaclab.sim.spawners.from_files import (
    GroundPlaneCfg,
    spawn_ground_plane,
)
from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner


# =============================================================================
# USD
# =============================================================================

USD_PATH = (str(Path(args_cli.usd_path).expanduser().resolve()) if args_cli.usd_path else
            str(Path(__file__).resolve().parents[1] / "usd" /
                ("humanoid_6dof_stand.usda" if args_cli.task in ("stand", "march") else "humanoid_6dof_floating.usda")))


# =============================================================================
# Policyが操作する6関節
# =============================================================================

CONTROLLED_JOINTS = [
    "left_hip_motor_joint2",
    "right_hip_motor_joint2",
    "left_leg_joint2",
    "right_leg_joint2",
    "left_leg_joint18",
    "right_leg_joint18",
]


# =============================================================================
# Robot Config
# =============================================================================

NOMINAL_JOINT_POS = {name: 0.0 for name in CONTROLLED_JOINTS}
NOMINAL_GRAVITY_COMP = {name: 0.0 for name in CONTROLLED_JOINTS}
if args_cli.stance_file:
    stance_config = json.loads(Path(args_cli.stance_file).read_text())
    NOMINAL_JOINT_POS = stance_config["joint_positions"]
    NOMINAL_GRAVITY_COMP.update(stance_config.get("gravity_compensation_nm", {}))
    if set(NOMINAL_GRAVITY_COMP) != set(CONTROLLED_JOINTS) or not all(
        math.isfinite(value) and abs(value) <= 6.6 for value in NOMINAL_GRAVITY_COMP.values()
    ):
        raise ValueError("Invalid standing gravity-compensation torque")
    if set(NOMINAL_JOINT_POS) != set(CONTROLLED_JOINTS):
        raise ValueError("Standing pose must specify exactly the six controlled joints")
    if not all(math.isfinite(value) and abs(value) <= 1.0 for value in NOMINAL_JOINT_POS.values()):
        raise ValueError("Standing joint angles must be finite radians within [-1, 1]")
START_HEIGHT, START_QUATERNION = grounded_pose_from_usd(
    USD_PATH, args_cli.initial_pitch_deg, joint_positions=NOMINAL_JOINT_POS
)
print(f"Grounded start: waist={START_HEIGHT:.4f} m, initial pitch={args_cli.initial_pitch_deg:.1f} deg, foot clearance=0.001 m", flush=True)

ROBOT_CFG = ArticulationCfg(

    prim_path="/World/envs/env_.*/HumanoidRobot",

    spawn=sim_utils.UsdFileCfg(
        usd_path=USD_PATH,
        activate_contact_sensors=True,
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(fix_root_link=False),
    ),

    init_state=ArticulationCfg.InitialStateCfg(

        # Compute from actual foot collision vertices, including any initial tilt.
        pos=(0.0, 0.0, START_HEIGHT),
        rot=START_QUATERNION,

        joint_pos=NOMINAL_JOINT_POS,

        joint_vel={
            ".*": 0.0,
        },
    ),

    actuators={
        "legs": create_gim8108_actuator(CONTROLLED_JOINTS, args_cli.motor_driver),
    },
)


# =============================================================================
# RL Environment Config
# =============================================================================

@configclass
class Humanoid6DofEnvCfg(DirectRLEnvCfg):

    # -------------------------------------------------------------------------
    # Simulation
    # -------------------------------------------------------------------------

    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 480.0,
        render_interval=8,
    )

    # Explicit DC/PD needs a finer physics step; keep policy at 60 Hz.
    # physics 480 Hz, policy 60 Hz
    decimation = 8

    # 1 episode = 10 sec
    episode_length_s = 10.0

    # -------------------------------------------------------------------------
    # Environments
    # -------------------------------------------------------------------------

    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=32,
        env_spacing=3.0,
        replicate_physics=True,
    )

    # -------------------------------------------------------------------------
    # RL spaces
    # -------------------------------------------------------------------------

    # 6 joint actions
    action_space = 6

    # V2's 34 values + yaw-frame foot positions (6), swing-foot displacement (2),
    # body displacement since each liftoff (2), last landing side (2), and heading error (2).
    observation_space = (72 if args_cli.track_line else 69 if args_cli.g1_profile == "sustain" else 67 if args_cli.g1_profile in ("twostep","fourstep","sustain") else 58 if args_cli.g1_profile == "loadshift" else 56 if args_cli.g1_profile in ("handoff","compact","loadshift","twostep","fourstep","sustain") else 54 if args_cli.g1_profile in ("transfer","steady","handoff","compact","loadshift","twostep","fourstep","sustain") else 52 if args_cli.g1_profile == "catch" else 48 if args_cli.g1_profile == "settle" else 46 if args_cli.g1_profile in ("lift","grip","grounded","advance","catch","transfer","steady","handoff","compact","loadshift","twostep","fourstep","sustain") else 38 if args_cli.g1_profile in ("landing","lift","grip","settle","grounded","advance","catch","transfer","steady","handoff","compact","loadshift","twostep","fourstep","sustain") else 36 if args_cli.g1_profile == "phase" else 32) if args_cli.task == "g1" else (52 if args_cli.task in ("stand", "march") else 48)
    task_mode = args_cli.task
    forward_axis_sign = -1.0 if args_cli.task == "g1" and args_cli.forward_axis == "-X" else 1.0
    max_stand_drift_m = 0.20
    march_clearance_m = 0.025

    state_space = 0

    # -------------------------------------------------------------------------
    # Robot
    # -------------------------------------------------------------------------

    robot_cfg: ArticulationCfg = ROBOT_CFG

    # Ordered as CONTROLLED_JOINTS: hip roll L/R, hip pitch L/R, knee L/R.
    action_scale = (0.18, 0.18, 0.45, 0.45, 0.40, 0.40)
    action_filter_alpha = 0.35
    max_target_speed = 2.5  # rad/s; limits changes in commanded positions
    gait_period_s = 0.8
    gait_stance_fraction = 0.60  # overlap permits brief double support
    swing_knee_edge_rad = math.radians(10.0)
    swing_knee_peak_rad = math.radians(45.0)
    swing_knee_sigma_rad = math.radians(15.0)
    swing_knee_reward_weight = 0.6
    foot_contact_force_threshold = 1.0  # N
    min_air_time_s = 0.08
    max_air_time_s = 0.45
    velocity_tracking_sigma = 0.30  # m/s
    action_rate_penalty_weight = 0.04
    joint_acceleration_penalty_weight = 1.0e-7
    joint_velocity_penalty_weight = 2.0e-4
    min_step_advance_m = 0.025
    target_step_advance_m = 0.08
    min_step_body_advance_m = 0.01
    min_landing_lead_m = 0.015

    # 目標前進速度
    target_forward_velocity = 0.5

    # Penalize roll/pitch tilt using gravity expressed in the waist frame.
    # At 30 degrees this subtracts 3 * sin(30 deg)^2 = 0.75 per step.
    orientation_penalty_weight = 3.0

    # Upright waist height is about 0.33 m. Allow small knee flexion, but
    # penalize crouching below 0.30 m: -0.5 at 0.25 m, -2 at 0.20 m.
    min_stance_height = 0.30
    low_stance_height_scale = 0.10
    low_stance_penalty_weight = 2.0

    # Ground contact by either cover of each knee/shin is undesirable.
    knee_contact_force_threshold = 1.0  # N
    knee_contact_penalty_weight = 2.0  # per contacting knee, per policy step
    # Forbidden contact: reset on the first policy step detecting >1 N.
    # A positive value can restore a grace period if needed.
    knee_contact_reset_time_s = 0.0


    # Upright contact height is about 0.33 m; allow normal stance and knee flexion.
    min_base_height = 0.20


# =============================================================================
# RL Environment
# =============================================================================

class Humanoid6DofEnv(DirectRLEnv):

    cfg: Humanoid6DofEnvCfg

    def __init__(
        self,
        cfg: Humanoid6DofEnvCfg,
        render_mode: str | None = None,
        **kwargs,
    ):

        print(
            "### DEBUG 0: ENV INIT START ###",
            flush=True,
        )

        super().__init__(
            cfg,
            render_mode,
            **kwargs,
        )

        print(
            "### DEBUG 1: ENV SUPER INIT DONE ###",
            flush=True,
        )

        if self.robot.is_fixed_base:
            raise RuntimeError("Walking requires a floating base; check the USD articulation root and world joint.")

        # ---------------------------------------------------------------------
        # Joint ID取得
        # ---------------------------------------------------------------------

        self._joint_ids, self._joint_names = (
            self.robot.find_joints(
                CONTROLLED_JOINTS, preserve_order=True
            )
        )

        print()
        print("======================================")
        print("CONTROLLED JOINTS")
        print("======================================")
        print("IDs   :", self._joint_ids)
        print("Names :", self._joint_names)
        print("======================================")
        print()

        self._knee_contact = torch.zeros((self.num_envs, 2), dtype=torch.bool, device=self.device)
        self._knee_contact_time = torch.zeros((self.num_envs, 2), device=self.device)
        if self.cfg.task_mode in ("march", "g1"):
            import itertools
            from humanoid_kinematics import HumanoidKinematics
            kin = HumanoidKinematics(USD_PATH)
            poses = kin.poses(NOMINAL_JOINT_POS)
            corners = [list(itertools.product(*zip(points.min(axis=0), points.max(axis=0))))
                       for points in kin.foot_points]
            self._march_corners = torch.tensor(corners, dtype=torch.float32, device=self.device)
            if self.cfg.task_mode == 'g1' and args_cli.g1_profile in ('contact', 'stride', 'balance', 'exchange', 'phase', 'landing', 'lift', 'grip', 'settle', 'grounded', 'advance', 'catch', 'transfer', 'steady', 'handoff', 'compact', 'loadshift', 'twostep', 'fourstep', 'sustain'):
                from humanoid_sole_geometry import padded_foot_support_vertices, verify_support_extrema
                supports, counts = padded_foot_support_vertices(kin.foot_points)
                self._g1_support_height_error = verify_support_extrema(kin.foot_points, supports)
                self._g1_sole_support_vertices = torch.tensor(supports, dtype=torch.float32, device=self.device)
                self._g1_sole_support_counts = counts
                print(f'Exact foot support vertices: {counts}; model collision meshes unchanged.', flush=True)

            self._march_nominal_feet = torch.tensor(
                [poses['/World/HumanoidRobot/' + name][:3, 3].tolist()
                 for name in ('RP_Calf_Foot', 'RP_Calf_Foot2')], device=self.device)
            self._march_foot_start = torch.zeros((self.num_envs, 2, 3), device=self.device)


        # ---------------------------------------------------------------------
        # Action buffers
        # ---------------------------------------------------------------------

        self.actions = torch.zeros(
            (self.num_envs, 6),
            device=self.device,
        )

        self.previous_actions = torch.zeros_like(
            self.actions
        )

        self.raw_actions = torch.zeros_like(self.actions)
        self.previous_raw_actions = torch.zeros_like(self.actions)
        self._action_scale = torch.tensor(self.cfg.action_scale, device=self.device)
        self._nominal_effort = torch.tensor([NOMINAL_GRAVITY_COMP[name] for name in self._joint_names],
                                            device=self.device).expand(self.num_envs, -1).clone()
        masses = self.robot.root_physx_view.get_masses().to(self.device)
        self._body_mass_weights = (masses / masses.sum(dim=1, keepdim=True)).unsqueeze(-1)
        self._feet_ids, names = self.robot.find_bodies(["RP_Calf_Foot", "RP_Calf_Foot2"], preserve_order=True)
        if len(self._feet_ids) != 2:
            raise RuntimeError(f"Expected two feet, got {names}")
        self._foot_contact = torch.zeros((self.num_envs, 2), dtype=torch.bool, device=self.device)
        self._transfer_age = torch.zeros((self.num_envs, 2), device=self.device)
        self._transfer_pending = torch.zeros_like(self._foot_contact)
        self._support_average = torch.full((self.num_envs,2),.5,device=self.device)
        self._support_elapsed = torch.zeros(self.num_envs,device=self.device)
        self._last_qualified_side = torch.full((self.num_envs,),-1,dtype=torch.long,device=self.device)
        self._foot_air_time = torch.zeros((self.num_envs, 2), device=self.device)
        self._touchdown_air_time = torch.zeros_like(self._foot_air_time)
        self._alternating_touchdown = torch.zeros_like(self._foot_contact)
        self._last_touchdown = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self._swing_foot_origin = torch.zeros((self.num_envs, 2, 3), device=self.device)
        self._swing_base_origin = torch.zeros_like(self._swing_foot_origin)
        self._swing_started = torch.zeros_like(self._foot_contact)
        self._foot_forward_advance = torch.zeros_like(self._foot_air_time)
        self._body_forward_advance = torch.zeros_like(self._foot_air_time)
        self._foot_advance_delta = torch.zeros_like(self._foot_air_time)
        self._landing_lead = torch.zeros_like(self._foot_air_time)
        self._episode_heading = torch.zeros((self.num_envs, 3), device=self.device)
        self._episode_heading[:, 0] = 1.0
        self._previous_root_pos = torch.zeros((self.num_envs, 3), device=self.device)
        self._forward_displacement = torch.zeros(self.num_envs, device=self.device)
        self._episode_start_pos = torch.zeros_like(self._previous_root_pos)
        self._gait_phase = torch.zeros(self.num_envs, device=self.device)
        self._previous_joint_velocity = torch.zeros_like(self.actions)
        self._joint_acceleration = torch.zeros_like(self.actions)

        # 初期関節角
        self._default_controlled_joint_pos = (
            self.robot.data.default_joint_pos[
                :,
                self._joint_ids
            ].clone()
        )

        self._joint_targets = self._default_controlled_joint_pos.clone()
        if self.cfg.task_mode == 'g1' and args_cli.g1_profile in ('landing','lift','grip','settle','grounded','advance','catch','transfer','steady','handoff','compact','loadshift','twostep','fourstep','sustain'):
            from humanoid_landing_task import LandingTask
            if args_cli.g1_profile == 'lift':
                from humanoid_landing_lift_task import LandingLiftTask as LandingTask
            if args_cli.g1_profile == 'grip':
                from humanoid_grip_task import LandingGripTask as LandingTask
            if args_cli.g1_profile == 'settle':
                from humanoid_landing_settle_task import LandingSettleTask as LandingTask
            if args_cli.g1_profile=='grounded':
                from humanoid_grounded_walk_task import GroundedWalkTask as LandingTask
            if args_cli.g1_profile=='advance':
                from humanoid_forward_walk_task import ForwardWalkTask as LandingTask
            if args_cli.g1_profile=='catch':
                from humanoid_support_catch_task import SupportCatchTask as LandingTask
            if args_cli.g1_profile=='transfer':
                from humanoid_load_transfer_task import LoadTransferTask as LandingTask
            if args_cli.g1_profile=='sustain':
                from humanoid_sustain_task import SustainTask as LandingTask
                if args_cli.straight_walk:
                    from humanoid_straight_walk_task import StraightWalkTask as LandingTask
                if args_cli.track_line:
                    from humanoid_line_walk_task import LineWalkTask as LandingTask
                if args_cli.robust_walk:
                    from humanoid_robust_walk_task import RobustLineWalkTask as LandingTask
                if args_cli.recenter_walk:
                    from humanoid_recenter_walk_task import RecenterWalkTask as LandingTask
                if args_cli.pace_walk:
                    from humanoid_pace_walk_task import PaceWalkTask as LandingTask
                if args_cli.line_refine_walk:
                    from humanoid_line_refine_task import LineRefineWalkTask as LandingTask
                if args_cli.speed_refine:
                    from humanoid_speed_refine_task import SpeedRefineWalkTask as LandingTask
                if args_cli.recovery_refine:
                    from humanoid_recovery_refine_task import RecoveryRefineWalkTask as LandingTask
            if args_cli.g1_profile=='fourstep':
                from humanoid_four_step_task import FourStepTask as LandingTask
            if args_cli.g1_profile=='twostep':
                from humanoid_two_step_task import TwoStepTask as LandingTask
            if args_cli.g1_profile=='loadshift':
                from humanoid_loadshift_task import LoadShiftTask as LandingTask
            if args_cli.g1_profile=='compact':
                from humanoid_compact_handoff_task import CompactHandoffTask as LandingTask
            if args_cli.g1_profile=='handoff':
                from humanoid_handoff_task import HandoffTask as LandingTask
            if args_cli.g1_profile=='steady':
                from humanoid_steady_support_task import SteadySupportTask as LandingTask
            self._landing_task = LandingTask(self,args_cli.landing_states_file,USD_PATH)

        print(
            "### DEBUG 2: ENV INIT COMPLETE ###",
            flush=True,
        )

    # =========================================================================
    # Scene
    # =========================================================================

    def _setup_scene(self):

        print(
            "### DEBUG: SETUP SCENE START ###",
            flush=True,
        )

        # Robot
        self.robot = Articulation(
            self.cfg.robot_cfg
        )

        # Ground
        ground_cfg=GroundPlaneCfg()
        if args_cli.task=='g1' and args_cli.g1_profile in ('grip','settle','grounded','advance','catch','transfer','steady','handoff','compact','loadshift','twostep','fourstep','sustain'):
            from humanoid_grip_task import MATERIAL, bind_grip_material
            ground_cfg.physics_material=sim_utils.RigidBodyMaterialCfg(**MATERIAL)
            bind_grip_material()
        spawn_ground_plane(prim_path="/World/ground",cfg=ground_cfg)

        # 複数環境生成
        self.scene.clone_environments(
            copy_from_source=False,
        )

        # Environment同士のcollisionを除外
        self.scene.filter_collisions(
            global_prim_paths=[
                "/World/ground"
            ]
        )

        # Sceneへ登録
        self.scene.articulations["robot"] = (
            self.robot
        )

        # One body per filtered sensor: this avoids the contact sensor's
        # many-body filtering limitation. Only forces against ground count.
        ground_collision = get_first_matching_child_prim(
            "/World/ground", predicate=lambda prim: prim.GetTypeName() == "Plane"
        )
        if ground_collision is None:
            raise RuntimeError("Ground collision plane not found")
        ground_collision_path = str(ground_collision.GetPath())
        self._knee_sensors = []
        knee_body_groups = (
            ("RP_Thigh_cover", "RP_Thigh_cover2", "RP_Calf_Link_cover_Inside_Left", "RP_Calf_Link_cover_Outside_Left"),
            ("RP_Thigh_cover3", "RP_Thigh_cover4", "RP_Calf_Link_cover_Inside_Right", "RP_Calf_Link_cover_Outside_Right"),
        )
        self._knee_bodies_per_side = len(knee_body_groups[0])
        for names in knee_body_groups:
            for name in names:
                sensor = ContactSensor(ContactSensorCfg(
                    prim_path=f"/World/envs/env_.*/HumanoidRobot/HumanoidRobot/{name}",
                    update_period=0.0,
                    filter_prim_paths_expr=[ground_collision_path],
                ))
                self.scene.sensors[f"knee_{name}"] = sensor
                self._knee_sensors.append(sensor)

        self._foot_sensors = []
        for name in ("RP_Calf_Foot", "RP_Calf_Foot2"):
            sensor = ContactSensor(ContactSensorCfg(
                prim_path=f"/World/envs/env_.*/HumanoidRobot/HumanoidRobot/{name}",
                update_period=0.0,
                filter_prim_paths_expr=[ground_collision_path],
                track_contact_points=True,
                max_contact_data_count_per_prim=16,
            ))
            self.scene.sensors[f"foot_{name}"] = sensor
            self._foot_sensors.append(sensor)

        if args_cli.play_debug or args_cli.diagnose or args_cli.eval_report or self.cfg.task_mode == "g1":
            self._debug_contacts = ContactSensor(ContactSensorCfg(
                prim_path="/World/envs/env_.*/HumanoidRobot/HumanoidRobot/.*",
                update_period=0.0,
            ))
            self.scene.sensors["debug_contacts"] = self._debug_contacts

        # Light
        light_cfg = sim_utils.DomeLightCfg(
            intensity=3000.0,
            color=(0.75, 0.75, 0.75),
        )

        light_cfg.func(
            "/World/Light",
            light_cfg,
        )

        print(
            "### DEBUG: SETUP SCENE COMPLETE ###",
            flush=True,
        )

    # =========================================================================
    # Action
    # =========================================================================

    def _pre_physics_step(
        self,
        actions: torch.Tensor,
    ) -> None:

        control=getattr(getattr(self,'_landing_task',None),'control_targets',None)
        previous_targets=self._joint_targets.clone() if control is not None else None
        self._previous_root_pos.copy_(self.robot.data.root_pos_w)
        self.previous_actions.copy_(self.actions)
        self.previous_raw_actions.copy_(self.raw_actions)
        self.raw_actions.copy_(actions.clamp(-1.0, 1.0))
        self.actions.lerp_(self.raw_actions, self.cfg.action_filter_alpha)
        desired = self._default_controlled_joint_pos + self._action_scale * self.actions
        max_delta = self.cfg.max_target_speed * self.step_dt
        self._joint_targets.add_((desired - self._joint_targets).clamp(-max_delta, max_delta))
        limits = self.robot.data.soft_joint_pos_limits[:, self._joint_ids]
        self._joint_targets.clamp_(min=limits[..., 0], max=limits[..., 1])
        if control is not None:
            control(previous_targets)
        self._previous_joint_velocity.copy_(self.robot.data.joint_vel[:, self._joint_ids])
        if getattr(self.cfg, "task_mode", "walk") in ("walk", "march", "g1"):
            self._gait_phase.add_(self.step_dt / self.cfg.gait_period_s).remainder_(1.0)

    def _apply_action(self) -> None:
        # Static standing support bias; the DC actuator still clips total torque.
        self.robot.set_joint_effort_target(self._nominal_effort, joint_ids=self._joint_ids)
        self.robot.set_joint_position_target(
            self._joint_targets,
            joint_ids=self._joint_ids,
        )

    # =========================================================================
    # Observation
    # =========================================================================

    def _get_observations(self) -> dict:

        # ---------------------------------------------------------------------
        # Base
        # ---------------------------------------------------------------------

        base_lin_vel = (
            self.robot.data.root_lin_vel_b
        )

        base_ang_vel = (
            self.robot.data.root_ang_vel_b
        )

        projected_gravity = (
            self.robot.data.projected_gravity_b
        )

        # ---------------------------------------------------------------------
        # Joint
        # ---------------------------------------------------------------------

        joint_pos = (
            self.robot.data.joint_pos[
                :,
                self._joint_ids
            ]
            -
            self.robot.data.default_joint_pos[
                :,
                self._joint_ids
            ]
        )

        joint_vel = (
            self.robot.data.joint_vel[
                :,
                self._joint_ids
            ]
        )

        # ---------------------------------------------------------------------
        # Concatenate
        # ---------------------------------------------------------------------

        if self.cfg.task_mode == "g1":
            from humanoid_g1_frames import vectors_in_forward_frame
            velocity = vectors_in_forward_frame(base_lin_vel, self.cfg.forward_axis_sign)
            angular = vectors_in_forward_frame(base_ang_vel, self.cfg.forward_axis_sign) * 0.2
            gravity = vectors_in_forward_frame(projected_gravity, self.cfg.forward_axis_sign)
            commands = velocity.new_tensor([self.cfg.target_forward_velocity, 0.0, 0.0]).expand(self.num_envs, -1)
            policy = torch.cat((velocity, angular, gravity, commands, joint_pos,
                                joint_vel * 0.05, self.actions,
                                torch.stack((torch.sin(2 * math.pi * self._gait_phase),
                                             torch.cos(2 * math.pi * self._gait_phase)), dim=1)), dim=-1)
            if getattr(self.cfg, 'observation_space', 32) in (36,38,46,48,52,54,56,58,67,69,72):
                from humanoid_g1_phase_rewards import contact_load_observations
                loads = torch.stack([sensor.data.force_matrix_w[:,0,0,2] for sensor in self._foot_sensors],dim=1)
                policy = torch.cat((policy,contact_load_observations(self._foot_contact,loads)),dim=1)
            if getattr(self.cfg,'observation_space',32)in (38,46,48,52,54,56,58,67,69,72):
                policy=torch.cat((policy,torch.nn.functional.one_hot(self._landing_task.goal,2).float()),dim=1)
            if getattr(self.cfg,'observation_space',32) in (46,48,52,54,56,58,67,69,72):
                policy=torch.cat((policy,self._landing_task.observation_features()),dim=1)
            return {"policy": policy}

        heading = planar_heading(self.robot.data.root_quat_w)
        lateral = torch.stack((-heading[:, 1], heading[:, 0], torch.zeros_like(heading[:, 0])), dim=1)
        relative_feet = self.robot.data.body_link_pos_w[:, self._feet_ids] - self.robot.data.root_pos_w[:, None, :]
        feet_local = torch.stack(((relative_feet * heading[:, None, :]).sum(dim=-1),
                                  (relative_feet * lateral[:, None, :]).sum(dim=-1),
                                  relative_feet[:, :, 2]), dim=-1)
        heading_error = torch.stack(((heading * self._episode_heading).sum(dim=1),
                                      (lateral * self._episode_heading).sum(dim=1)), dim=1)
        last_side = torch.stack((self._last_touchdown == 0, self._last_touchdown == 1), dim=1).float()
        obs = torch.cat(
            (
                base_lin_vel,          # 3
                base_ang_vel,          # 3
                projected_gravity,     # 3
                joint_pos,             # 6
                joint_vel,             # 6
                self.actions,          # 6
                torch.stack((torch.sin(2 * math.pi * self._gait_phase),
                             torch.cos(2 * math.pi * self._gait_phase)), dim=1),
                self._foot_contact.float(),
                self._foot_air_time.clamp(max=1.0),
                (self.robot.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]).unsqueeze(1),
                feet_local.flatten(start_dim=1),
                self._foot_forward_advance.clamp(-0.5, 0.5),
                self._body_forward_advance.clamp(-0.5, 0.5),
                last_side,
                heading_error,
            ),
            dim=-1,
        )

        if self.cfg.task_mode in ("stand", "march"):
            com = (self.robot.data.body_com_pos_w * self._body_mass_weights).sum(dim=1)
            feet_center = self._standing_support_center()
            com_offset = com - feet_center
            com_local = torch.stack(((com_offset * heading).sum(dim=1),
                                     (com_offset * lateral).sum(dim=1)), dim=1)
            drift = self.robot.data.root_pos_w - self._episode_start_pos
            drift_local = torch.stack(((drift * heading).sum(dim=1),
                                       (drift * lateral).sum(dim=1)), dim=1)
            obs = torch.cat((obs, com_local, drift_local), dim=1)
        return {"policy": obs}

    # =========================================================================
    # Reward
    # =========================================================================

    def _update_foot_state(self):
        forces = torch.stack([
            sensor.data.force_matrix_w.norm(dim=-1).amax(dim=(1, 2))
            for sensor in self._foot_sensors
        ], dim=1)
        contact = forces > self.cfg.foot_contact_force_threshold
        touchdown = contact & ~self._foot_contact
        liftoff = self._foot_contact & ~contact
        positions = self.robot.data.body_link_pos_w[:, self._feet_ids]
        base = self.robot.data.root_pos_w[:, None, :].expand_as(positions)
        self._swing_foot_origin.copy_(torch.where(liftoff.unsqueeze(-1), positions, self._swing_foot_origin))
        self._swing_base_origin.copy_(torch.where(liftoff.unsqueeze(-1), base, self._swing_base_origin))
        self._swing_started.copy_((self._swing_started | liftoff) & ~(contact & ~touchdown))
        advance = ((positions - self._swing_foot_origin) * self._episode_heading[:, None, :]).sum(dim=-1)
        body_advance = ((base - self._swing_base_origin) * self._episode_heading[:, None, :]).sum(dim=-1)
        self._foot_advance_delta.copy_(torch.where(
            self._swing_started & ~liftoff, advance - self._foot_forward_advance, 0.0
        ))
        self._foot_forward_advance.copy_(torch.where(self._swing_started, advance, 0.0))
        self._body_forward_advance.copy_(torch.where(self._swing_started, body_advance, 0.0))
        self._landing_lead.copy_(((positions - positions.flip(dims=(1,)))
                                 * self._episode_heading[:, None, :]).sum(dim=-1))
        self._forward_displacement.copy_(((self.robot.data.root_pos_w - self._previous_root_pos)
                                         * self._episode_heading).sum(dim=1))
        self._touchdown_air_time.copy_(torch.where(touchdown, self._foot_air_time, 0.0))
        self._foot_air_time.copy_(torch.where(contact, 0.0, self._foot_air_time + self.step_dt))
        # Simultaneous landings never earn the alternating-step reward.
        single_landing = touchdown.sum(dim=1) == 1
        foot = touchdown.long().argmax(dim=1)
        alternate = single_landing & ((self._last_touchdown < 0) | (foot != self._last_touchdown))
        self._alternating_touchdown.copy_(touchdown & alternate.unsqueeze(1) & self._swing_started)
        self._last_touchdown.copy_(torch.where(single_landing, foot, self._last_touchdown))
        self._foot_contact.copy_(contact)
        self._joint_acceleration.copy_(
            (self.robot.data.joint_vel[:, self._joint_ids] - self._previous_joint_velocity) / self.step_dt
        )

    def _get_rewards(self) -> torch.Tensor:
        from humanoid_walk_rewards import walking_terms

        data = self.robot.data
        # Contact-point velocity includes rotation: a stationary sole should
        # not be penalized just because the ankle/COM moves around it.
        foot_positions = data.body_link_pos_w[:, self._feet_ids]
        foot_velocity = data.body_link_lin_vel_w[:, self._feet_ids]
        foot_angular_velocity = data.body_link_ang_vel_w[:, self._feet_ids]
        contact_points = torch.stack([
            sensor.data.contact_pos_w[:, 0, 0, :] for sensor in self._foot_sensors
        ], dim=1)
        lever = torch.nan_to_num(contact_points - foot_positions, nan=0.0, posinf=0.0, neginf=0.0)
        sole_velocity = foot_velocity + torch.cross(foot_angular_velocity, lever, dim=-1)
        if self.cfg.task_mode == "g1":
            return self._get_g1_rewards(sole_velocity)
        if self.cfg.task_mode in ("stand", "march"):
            return self._get_standing_rewards(sole_velocity)
        forward_speed = self._forward_displacement / self.step_dt
        terms = walking_terms(
            forward_speed, self._foot_contact, self._gait_phase,
            sole_velocity, self.cfg,
        )
        landing = landing_terms(
            self._foot_contact, self._touchdown_air_time, self._alternating_touchdown,
            self._foot_forward_advance, self._body_forward_advance, self._landing_lead,
            self._foot_advance_delta, self._swing_started & ~self._foot_contact,
            forward_speed, self.cfg,
        )
        heading = planar_heading(data.root_quat_w)
        heading_alignment = (heading * self._episode_heading).sum(dim=1)
        base_height = data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
        knee_ids = [self._joint_ids[self._joint_names.index(name)] for name in
                    ("left_leg_joint18", "right_leg_joint18")]
        knee_flexion = data.joint_pos[:, knee_ids] - data.joint_pos_limits[:, knee_ids, 0]
        knee_swing = knee_swing_terms(knee_flexion, self._foot_contact,
                                      self._gait_phase, forward_speed, self.cfg)
        low_stance = ((self.cfg.min_stance_height - base_height).clamp(min=0.0)
                      / self.cfg.low_stance_height_scale).square()
        upright = (-data.projected_gravity_b[:, 2]).clamp(0.0, 1.0)
        roll_pitch = data.projected_gravity_b[:, :2].square().sum(dim=1)
        action_rate = (self.raw_actions - self.previous_raw_actions).square().sum(dim=1)
        joint_velocity = data.joint_vel[:, self._joint_ids].square().sum(dim=1)
        joint_acceleration = self._joint_acceleration.square().sum(dim=1)
        penalties = {
            "lateral_velocity": 0.8 * data.root_lin_vel_b[:, 1].square(),
            "vertical_velocity": 0.5 * data.root_lin_vel_w[:, 2].square(),
            "orientation": self.cfg.orientation_penalty_weight * roll_pitch + data.projected_gravity_b[:, 1].square(),
            "heading": 0.5 * (1.0 - heading_alignment),
            "angular_velocity": 0.25 * data.root_ang_vel_b[:, :2].square().sum(dim=1)
                                + 0.1 * data.root_ang_vel_b[:, 2].square(),
            "low_stance": self.cfg.low_stance_penalty_weight * low_stance,
            "knee_contact": self.cfg.knee_contact_penalty_weight * self._knee_contact.sum(dim=1),
            "foot_slip": 1.0 * terms["slip"],
            "both_feet_airborne": 1.0 * terms["flight"],
            "action_rate": self.cfg.action_rate_penalty_weight * action_rate,
            "joint_velocity": self.cfg.joint_velocity_penalty_weight * joint_velocity,
            "joint_acceleration": self.cfg.joint_acceleration_penalty_weight * joint_acceleration,
            "action_magnitude": 0.005 * self.actions.square().sum(dim=1),
            "termination": 2.0 * self.reset_terminated.float(),
        }
        rewards = {
            "velocity_tracking": 5.0 * terms["tracking"],
            "forward_progress": 2.0 * terms["progress"],
            "alternating_contact": 0.35 * terms["phase_contact"],
            "feet_air_time": 0.5 * landing["air_time"],
            "forward_landing": 2.0 * landing["step"],
            "forward_swing": 0.30 * landing["swing"],
            "swing_knee_flexion": (self.cfg.swing_knee_reward_weight * knee_swing["reward"]
                                    * (-data.projected_gravity_b[:, 2] > 0.9)
                                    * (base_height >= self.cfg.min_stance_height)),
            "upright": 0.10 * upright,
            "height": 0.30 * torch.exp(-((base_height - 0.32) / 0.05).square()),
            "alive": torch.full_like(base_height, 0.02),
        }
        reward = sum(rewards.values()) - sum(penalties.values())
        self.extras["log"] = {
            **{f"Reward/{name}": value.mean() for name, value in rewards.items()},
            **{f"Penalty/{name}": value.float().mean() for name, value in penalties.items()},
            "Motion/forward_velocity_m_s": forward_speed.mean(),
            "Motion/net_forward_distance_m": ((data.root_pos_w - self._episode_start_pos)
                                               * self._episode_heading).sum(dim=1).mean(),
            "Gait/forward_landing_count_per_step": landing["valid_landing"].float().sum(dim=1).mean(),
            "Gait/forward_step_advance_m": (self._foot_forward_advance * landing["valid_landing"]).sum()
                                          / landing["valid_landing"].sum().clamp(min=1),
            "Gait/knee_flexion_deg": torch.rad2deg(knee_flexion).mean(),
            "Gait/swing_knee_flexion_deg": (torch.rad2deg(knee_flexion) * knee_swing["active"]).sum()
                                           / knee_swing["active"].sum().clamp(min=1),
            "Motion/tracking_error_m_s": (forward_speed - self.cfg.target_forward_velocity).abs().mean(),
            "Posture/mean_base_height_m": base_height.mean(),
            "Posture/tilt_deg": torch.rad2deg(torch.acos(upright)).mean(),
            "Contact/knee_fraction": self._knee_contact.float().mean(),
            "Contact/left_foot": self._foot_contact[:, 0].float().mean(),
            "Contact/right_foot": self._foot_contact[:, 1].float().mean(),
            "Contact/both_airborne": terms["flight"].mean(),
            "Contact/sole_slip_m_s": (sole_velocity[:, :, :2].norm(dim=-1)
                                     * self._foot_contact).sum() / self._foot_contact.sum().clamp(min=1),
            "Termination/knee": self._knee_contact.any(dim=1).float().mean(),
        }
        return reward

    def _standing_support_center(self):
        points = torch.stack([sensor.data.contact_pos_w[:, 0, 0, :] for sensor in self._foot_sensors], dim=1)
        valid = self._foot_contact & torch.isfinite(points).all(dim=-1)
        weights = valid.float()
        center = (torch.nan_to_num(points, nan=0.0, posinf=0.0, neginf=0.0) * weights.unsqueeze(-1)).sum(dim=1)
        center = center / weights.sum(dim=1, keepdim=True).clamp(min=1.0)
        fallback = self.robot.data.body_link_pos_w[:, self._feet_ids].mean(dim=1)
        return torch.where(valid.any(dim=1, keepdim=True), center, fallback)

    def _get_g1_rewards(self, sole_velocity):
        from isaaclab.utils.math import quat_apply
        from humanoid_g1_rewards import g1_walking_terms
        data = self.robot.data
        from humanoid_g1_frames import forward_heading
        heading = forward_heading(data.root_quat_w, self.cfg.forward_axis_sign)
        lateral = torch.stack((-heading[:, 1], heading[:, 0], torch.zeros_like(heading[:, 0])), dim=1)
        velocity = torch.stack(((data.root_lin_vel_w * heading).sum(dim=1),
                                (data.root_lin_vel_w * lateral).sum(dim=1), data.root_lin_vel_w[:, 2]), dim=1)
        height = data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
        foot_pos = data.body_link_pos_w[:, self._feet_ids]
        support_points = self._g1_sole_support_vertices if args_cli.g1_profile in ('contact', 'stride', 'balance', 'exchange', 'phase', 'landing', 'lift', 'grip', 'settle', 'grounded', 'advance', 'catch', 'transfer', 'steady', 'handoff', 'compact', 'loadshift', 'twostep', 'fourstep', 'sustain') else self._march_corners
        point_count = support_points.shape[1]
        quat = data.body_link_quat_w[:, self._feet_ids, None, :].expand(-1, -1, point_count, -1)
        local = support_points.unsqueeze(0).expand(self.num_envs, -1, -1, -1)
        corners = quat_apply(quat.reshape(-1, 4), local.reshape(-1, 3)).reshape(self.num_envs, 2, point_count, 3)
        sole_height = foot_pos[:, :, 2] + corners[:, :, :, 2].amin(dim=2) - self.scene.env_origins[:, None, 2]
        if not hasattr(self, '_g1_undesired_ids'):
            self._g1_undesired_ids = [i for i, name in enumerate(self._debug_contacts.body_names)
                                      if name not in ('RP_Calf_Foot', 'RP_Calf_Foot2')]
        forces = self._debug_contacts.data.net_forces_w_history[:, :, self._g1_undesired_ids].norm(dim=-1).amax(dim=1)
        undesired = (forces > 1.0).float().sum(dim=1)
        q = data.joint_pos[:, self._joint_ids]
        roll_indices = [self._joint_names.index(name) for name in ('left_hip_motor_joint2', 'right_hip_motor_joint2')]
        common = (
            velocity, data.root_ang_vel_b, data.projected_gravity_b, height,
            self._foot_contact, sole_height, sole_velocity, self._gait_phase,
            q, data.joint_vel[:, self._joint_ids], self._joint_acceleration,
            data.applied_torque[:, self._joint_ids], self.raw_actions - self.previous_raw_actions,
            data.soft_joint_pos_limits[:, self._joint_ids],
            (q - self._default_controlled_joint_pos)[:, roll_indices], undesired,
            self.reset_terminated, START_HEIGHT, self.cfg.target_forward_velocity,
            self.cfg.gait_stance_fraction, self.cfg.march_clearance_m)
        if args_cli.g1_profile in ('landing','lift','grip','settle','grounded','advance','catch','transfer','steady','handoff','compact','loadshift','twostep','fourstep','sustain'):
            normal_forces=torch.stack([s.data.force_matrix_w[:,0,0,2].clamp(min=0) for s in self._foot_sensors],dim=1)
            return self._landing_task.reward(common,normal_forces)
        events = {}
        support_diagnostics = {}
        if args_cli.g1_profile in ('progress', 'contact', 'stride', 'balance', 'exchange', 'phase', 'landing', 'lift', 'grip', 'settle', 'grounded', 'advance', 'catch', 'transfer', 'steady', 'handoff', 'compact', 'loadshift', 'twostep', 'fourstep', 'sustain'):
            from humanoid_g1_progress_rewards import g1_progress_terms
            event_state = dict(measured_forward_speed=self._forward_displacement / self.step_dt,
                alternating_touchdown=self._alternating_touchdown,
                touchdown_air_time=self._touchdown_air_time,
                foot_advance=self._foot_forward_advance,
                body_advance=self._body_forward_advance, foot_lead=self._landing_lead)
            if args_cli.g1_profile in ('contact', 'stride', 'balance', 'exchange', 'phase', 'landing', 'lift', 'grip', 'settle', 'grounded', 'advance', 'catch', 'transfer', 'steady', 'handoff', 'compact', 'loadshift', 'twostep', 'fourstep', 'sustain'):
                from humanoid_g1_contact_rewards import g1_contact_terms
                if args_cli.g1_profile == 'stride':
                    from humanoid_g1_stride_rewards import g1_stride_terms as g1_contact_terms
                if args_cli.g1_profile == 'balance':
                    from humanoid_g1_balance_rewards import g1_balance_terms as g1_contact_terms
                normal_forces = torch.stack([sensor.data.force_matrix_w[:,0,0,2].clamp(min=0)
                                             for sensor in self._foot_sensors], dim=1)
                if args_cli.g1_profile in ('exchange','phase'):
                    from humanoid_g1_exchange_rewards import g1_exchange_terms as g1_contact_terms, support_history_step
                    if args_cli.g1_profile == 'phase':
                        from humanoid_g1_phase_rewards import g1_phase_terms as g1_contact_terms
                    self._support_average[:], self._support_elapsed[:] = support_history_step(
                        self._support_average, self._support_elapsed, normal_forces, self.step_dt)
                    event_state.update(support_average=self._support_average,
                                       support_elapsed=self._support_elapsed, foot_air_time=self._foot_air_time)
                rewards, penalties, events, support_diagnostics = g1_contact_terms(
                    *common, normal_forces=normal_forces, **event_state)
                if args_cli.g1_profile in ('balance','exchange','phase'):
                    from humanoid_g1_balance_rewards import stable_transfer_step
                    if args_cli.g1_profile in ('exchange','phase'):
                        from humanoid_g1_exchange_rewards import stable_transfer_step
                    safe_transfer = ((-data.projected_gravity_b[:,2] > 0.939693)
                                     & (height >= START_HEIGHT-.06) & ~self.reset_terminated)
                    valid_landing = (self._alternating_touchdown & (self._touchdown_air_time >= .05)
                        & (self._foot_forward_advance >= .02) & (self._body_forward_advance >= .005)
                        & (self._landing_lead >= .005) & self._foot_contact
                        & self._foot_contact.flip(dims=(1,)))
                    if args_cli.g1_profile in ('exchange','phase'):
                        from humanoid_g1_exchange_rewards import qualified_landing_step
                        candidate = ((self._touchdown_air_time >= .05) & (self._foot_forward_advance >= .02)
                            & (self._body_forward_advance >= .005) & (self._landing_lead >= .005)
                            & self._foot_contact & self._foot_contact.flip(dims=(1,)) & safe_transfer.unsqueeze(1))
                        self._last_qualified_side[:], valid_landing, landing_bonus = qualified_landing_step(
                            self._last_qualified_side, candidate)
                        events['alternating_forward_touchdown'] = landing_bonus
                        support_diagnostics['qualified_landing_count'] = valid_landing.float().sum(dim=1)
                    self._transfer_age[:], self._transfer_pending[:], transfer_bonus = stable_transfer_step(
                        self._transfer_age, self._transfer_pending, valid_landing, self._foot_contact,
                        normal_forces, sole_velocity, safe_transfer, self.step_dt)
                    events['stable_load_transfer'] = transfer_bonus
                    support_diagnostics['pending_load_transfer'] = self._transfer_pending.float().sum(dim=1)
            else:
                rewards, penalties, events = g1_progress_terms(*common, **event_state)
        else:
            rewards, penalties = g1_walking_terms(*common)
        self.extras['log'] = {
            **{f'Reward/{key}': value.mean() for key, value in rewards.items()},
            **{f'Penalty/{key}': value.mean() for key, value in penalties.items()},
            **{f'EventReward/{key}': value.mean() for key, value in events.items()},
            **{f'G1/{key}': value.mean() for key, value in support_diagnostics.items()},
            'G1/forward_speed_m_s': velocity[:, 0].mean(),
            'G1/world_x_speed_m_s': data.root_lin_vel_w[:, 0].mean(),
            'G1/lateral_speed_m_s': velocity[:, 1].abs().mean(),
            'G1/height_m': height.mean(),
            'G1/tilt_deg': torch.rad2deg(torch.acos((-data.projected_gravity_b[:, 2]).clamp(-1, 1))).mean(),
            'G1/episode_time_s': self.episode_length_buf.float().mean() * self.step_dt,
            'G1/single_support': (self._foot_contact.sum(dim=1) == 1).float().mean(),
            'G1/both_airborne': (~self._foot_contact.any(dim=1)).float().mean(),
            'G1/sole_clearance_m': sole_height.clamp(min=0).mean(),
            'G1/knee_contact_fraction': self._knee_contact.float().mean(),
            'G1/actual_forward_progress_m_s': (self._forward_displacement / self.step_dt).mean(),
            'G1/confirmed_alternating_landings': self._alternating_touchdown.float().sum(dim=1).mean(),
        }
        if args_cli.eval_report:
            self._eval_snapshot['valid_forward_landing_count'] = events.get('alternating_forward_touchdown', torch.zeros(self.num_envs, device=self.device)) / (0.5 if args_cli.g1_profile == 'balance' else 0.3 if args_cli.g1_profile == 'stride' else 0.1)
            if args_cli.g1_profile in ('exchange','phase'):
                self._eval_snapshot['valid_forward_landing_count'] = support_diagnostics['qualified_landing_count'].clone()
            self._eval_snapshot['clearance_reward_rate'] = rewards['feet_clearance'].clone()
            for i in (0,1):
                self._eval_snapshot[f'foot/{i}/reward_sole_height_m'] = sole_height[:,i].clone()
        return (sum(rewards.values()) - sum(penalties.values())) * self.step_dt + sum(events.values())

    def _get_standing_rewards(self, sole_velocity):
        from humanoid_stand_rewards import standing_terms, scale_standing_terms
        data = self.robot.data
        height = data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
        displacement = data.root_pos_w - self._episode_start_pos
        heading = self._episode_heading
        lateral = torch.stack((-heading[:, 1], heading[:, 0], torch.zeros_like(heading[:, 0])), dim=1)
        com = (data.body_com_pos_w * self._body_mass_weights).sum(dim=1)
        center = self._standing_support_center()
        relative = com - center
        com_offset = torch.stack(((relative * heading).sum(dim=1), (relative * lateral).sum(dim=1)), dim=1)
        rewards, penalties = standing_terms(
            data.projected_gravity_b, data.root_lin_vel_w, data.root_ang_vel_b, height,
            displacement[:, :2], self._foot_contact, sole_velocity, com_offset,
            data.joint_vel[:, self._joint_ids], self._joint_acceleration,
            self.raw_actions - self.previous_raw_actions, self.actions,
            self.reset_terminated, START_HEIGHT,
        )
        if self.cfg.task_mode == "march":
            from isaaclab.utils.math import quat_apply
            from humanoid_march_rewards import marching_terms
            foot_pos = data.body_link_pos_w[:, self._feet_ids]
            q = data.body_link_quat_w[:, self._feet_ids, None, :].expand(-1, -1, 8, -1)
            local = self._march_corners.unsqueeze(0).expand(self.num_envs, -1, -1, -1)
            corners = quat_apply(q.reshape(-1, 4), local.reshape(-1, 3)).reshape(self.num_envs, 2, 8, 3)
            sole_height = (foot_pos[:, :, 2] + corners[:, :, :, 2].amin(dim=2)
                           - self.scene.env_origins[:, None, 2])
            march_rewards, march_penalties, _ = marching_terms(
                self._gait_phase, self._foot_contact, sole_height, displacement[:, :2],
                foot_pos[:, :, :2] - self._march_foot_start[:, :, :2], self.cfg)
            # Static double support and foot-lift costs would contradict marching.
            rewards.pop("double_support")
            penalties.pop("foot_lift")
            stable = ((-data.projected_gravity_b[:, 2] > 0.90)
                      & (height >= START_HEIGHT - 0.05))
            rewards.update({key: value * stable for key, value in march_rewards.items()})
            penalties.update(march_penalties)
        penalties["knee_contact"] = 2.0 * self._knee_contact.sum(dim=1)
        alignment = (planar_heading(data.root_quat_w) * self._episode_heading).sum(dim=1)
        penalties["heading"] = 0.25 * (1.0 - alignment)
        rewards, penalties = scale_standing_terms(rewards, penalties, self.step_dt)
        self.extras["log"] = {
            **{f"Reward/{key}": value.mean() for key, value in rewards.items()},
            **{f"Penalty/{key}": value.float().mean() for key, value in penalties.items()},
            "Stand/episode_time_s": self.episode_length_buf.float().mean() * self.step_dt,
            "Stand/height_m": height.mean(),
            "Stand/tilt_deg": torch.rad2deg(torch.acos((-data.projected_gravity_b[:, 2]).clamp(-1, 1))).mean(),
            "Stand/drift_m": displacement[:, :2].norm(dim=1).mean(),
            "Stand/horizontal_speed_m_s": data.root_lin_vel_w[:, :2].norm(dim=1).mean(),
            "Stand/double_support": self._foot_contact.all(dim=1).float().mean(),
            "Stand/both_airborne": (~self._foot_contact.any(dim=1)).float().mean(),
            "Stand/com_offset_x_m": com_offset[:, 0].abs().mean(),
            "Stand/com_offset_y_m": com_offset[:, 1].abs().mean(),
            "Stand/failure_fraction_per_step": self.reset_terminated.float().mean(),
            "Stand/fall_fraction_per_step": self._physical_fall_mask.float().mean(),
            "Stand/drift_reset_fraction_per_step": self._drift_only_reset_mask.float().mean(),
            "Stand/timeout_fraction_per_step": self.reset_time_outs.float().mean(),
        }
        if self.cfg.task_mode == "march":
            self.extras["log"].update({
                "March/sole_clearance_m": sole_height.clamp(min=0).mean(),
                "March/single_support": (self._foot_contact.sum(dim=1) == 1).float().mean(),
                "March/alternating_touchdowns": self._alternating_touchdown.float().sum(dim=1).mean(),
            })
        return sum(rewards.values()) - sum(penalties.values())

    # =========================================================================
    # Termination
    # =========================================================================

    def _get_dones(self):
        previous_eval_contact = self._foot_contact.clone() if args_cli.eval_report else None
        self._update_foot_state()
        if args_cli.play_debug and self.common_step_counter % 120 == 0:
            contact_forces = self._debug_contacts.data.net_forces_w[0].norm(dim=-1)
            contacting = [
                (self._debug_contacts.body_names[i], round(contact_forces[i].item(), 2))
                for i in (contact_forces > self.cfg.knee_contact_force_threshold).nonzero().flatten().tolist()
            ]
            print(f"GROUND CONTACTS: {contacting}", flush=True)
        forces = torch.stack([
            sensor.data.force_matrix_w.norm(dim=-1).amax(dim=(1, 2))
            for sensor in self._knee_sensors
        ], dim=1).reshape(self.num_envs, 2, self._knee_bodies_per_side)
        self._knee_contact[:] = forces.amax(dim=2) > self.cfg.knee_contact_force_threshold
        self._knee_contact_time[:] = torch.where(
            self._knee_contact, self._knee_contact_time + self.step_dt, 0.0
        )
        knee_grounded = (
            self._knee_contact
            & (self._knee_contact_time >= self.cfg.knee_contact_reset_time_s)
        ).any(dim=1)

        # ---------------------------------------------------------------------
        # 時間切れ
        # ---------------------------------------------------------------------

        time_out = (
            self.episode_length_buf
            >= self.max_episode_length - 1
        )

        # ---------------------------------------------------------------------
        # 高さ
        # ---------------------------------------------------------------------

        base_height = (
            self.robot.data.root_pos_w[:, 2]
            - self.scene.env_origins[:, 2]
        )

        fallen_height = (
            base_height
            < self.cfg.min_base_height
        )

        # ---------------------------------------------------------------------
        # 姿勢
        # ---------------------------------------------------------------------

        fallen_orientation = (
            self.robot.data.projected_gravity_b[:, 2]
            > -0.5
        )

        standing_drift = ((self.robot.data.root_pos_w[:, :2] - self._episode_start_pos[:, :2]).norm(dim=1)
                          > self.cfg.max_stand_drift_m) if self.cfg.task_mode in ("stand", "march") else torch.zeros_like(fallen_height)
        drift_limit_exceeded = standing_drift.clone()
        if args_cli.eval_ignore_drift:
            standing_drift = torch.zeros_like(standing_drift)
        self._physical_fall_mask = fallen_height | fallen_orientation | knee_grounded
        self._drift_only_reset_mask = standing_drift & ~self._physical_fall_mask
        terminated = self._physical_fall_mask | standing_drift
        if hasattr(self,'_landing_task'):
            self._landing_task.update_events()
            terminated=terminated | self._landing_task.success
        if args_cli.eval_report:
            self._eval_snapshot = {
                "episode_step": self.episode_length_buf.clone(),
                "gait_phase": self._gait_phase.clone(),
                "forward_distance_m": ((self.robot.data.root_pos_w - self._episode_start_pos) * self._episode_heading).sum(dim=1),
                "forward_delta_m": self._forward_displacement.clone(),
                "height_m": base_height.clone(),
                "tilt_deg": torch.rad2deg(torch.acos((-self.robot.data.projected_gravity_b[:, 2]).clamp(-1, 1))),
                "horizontal_speed_m_s": self.robot.data.root_lin_vel_w[:, :2].norm(dim=1),
                "drift_m": (self.robot.data.root_pos_w[:, :2] - self._episode_start_pos[:, :2]).norm(dim=1),
                "double_support": self._foot_contact.all(dim=1),
                "both_airborne": ~self._foot_contact.any(dim=1),
                "height_fail": fallen_height.clone(), "tilt_fail": fallen_orientation.clone(),
                "knee_fail": knee_grounded.clone(), "drift_fail": standing_drift.clone(),
                "drift_limit_exceeded": drift_limit_exceeded, "timeout": time_out.clone(),
            }
        if args_cli.eval_report:
            data = self.robot.data
            com = (data.body_com_pos_w * self._body_mass_weights).sum(dim=1)
            support = self._standing_support_center()
            heading = self._episode_heading
            lateral = torch.stack((-heading[:, 1], heading[:, 0], torch.zeros_like(heading[:, 0])), dim=1)
            self._eval_snapshot.update({
                "com_support_x_m": ((com - support) * heading).sum(dim=1),
                "com_support_y_m": ((com - support) * lateral).sum(dim=1),
                "com_x_m": ((com - self._episode_start_pos) * heading).sum(dim=1),
                "com_z_m": com[:, 2] - self.scene.env_origins[:, 2],
                "support_x_m": ((support - self._episode_start_pos) * heading).sum(dim=1),
                "root_forward_velocity_m_s": (data.root_lin_vel_w * heading).sum(dim=1),
                "root_pitch_rate_rad_s": data.root_ang_vel_b[:, 1].clone(),
                "projected_gravity_x": data.projected_gravity_b[:, 0].clone(),
                "clipped_action_fraction": (self.raw_actions.abs() >= 0.999).float().mean(dim=1),
            })
            limits = self.robot.actuators["legs"].effort_limit
            torques = data.applied_torque[:, self._joint_ids]
            self._eval_snapshot["torque_saturation_fraction"] = (torques.abs() >= 0.95 * limits).float().mean(dim=1)
            for index, name in enumerate(self._joint_names):
                self._eval_snapshot[f"joint/{name}/position_rad"] = data.joint_pos[:, self._joint_ids[index]].clone()
                self._eval_snapshot[f"joint/{name}/target_rad"] = self._joint_targets[:, index].clone()
                self._eval_snapshot[f"joint/{name}/velocity_rad_s"] = data.joint_vel[:, self._joint_ids[index]].clone()
                self._eval_snapshot[f"joint/{name}/torque_nm"] = torques[:, index].clone()
                self._eval_snapshot[f"joint/{name}/torque_limit_nm"] = limits[:, index].clone()
                self._eval_snapshot[f"joint/{name}/action"] = self.raw_actions[:, index].clone()
            for index, sensor in enumerate(self._foot_sensors):
                force = sensor.data.force_matrix_w[:, 0, 0]
                self._eval_snapshot[f"foot/{index}/normal_force_n"] = force.norm(dim=1)
                self._eval_snapshot[f"foot/{index}/contact"] = self._foot_contact[:, index].clone()
                self._eval_snapshot[f"foot/{index}/touchdown"] = self._foot_contact[:, index] & ~previous_eval_contact[:, index]
                self._eval_snapshot[f"foot/{index}/liftoff"] = ~self._foot_contact[:, index] & previous_eval_contact[:, index]
                self._eval_snapshot[f"foot/{index}/normal_force_z_n"] = force[:, 2].clamp(min=0)
                self._eval_snapshot[f"foot/{index}/air_time_s"] = self._foot_air_time[:, index].clone()
                self._eval_snapshot[f"foot/{index}/touchdown_air_time_s"] = self._touchdown_air_time[:, index].clone()
                self._eval_snapshot[f"foot/{index}/forward_advance_m"] = self._foot_forward_advance[:, index].clone()
                self._eval_snapshot[f"foot/{index}/body_advance_m"] = self._body_forward_advance[:, index].clone()
                self._eval_snapshot[f"foot/{index}/landing_lead_m"] = self._landing_lead[:, index].clone()
            from isaaclab.utils.math import quat_apply
            if not hasattr(self, '_eval_foot_vertices'):
                from humanoid_diagnostics import foot_collision_geometry
                from itertools import product
                geometry, _ = foot_collision_geometry(USD_PATH)
                self._eval_foot_vertices = [torch.tensor(points, dtype=torch.float32, device=self.device) for points in geometry]
                self._eval_foot_corners = [torch.tensor(list(product(*zip(points.min(axis=0), points.max(axis=0)))), dtype=torch.float32, device=self.device) for points in geometry]
            for index, sensor in enumerate(self._foot_sensors):
                body_id = self._feet_ids[index]
                position = data.body_link_pos_w[:, body_id]
                quaternion = data.body_link_quat_w[:, body_id]
                point = sensor.data.contact_pos_w[:, 0, 0, :]
                finite = torch.isfinite(point).all(dim=1)
                lever = torch.where(finite.unsqueeze(1), point - position, torch.zeros_like(position))
                velocity = data.body_link_lin_vel_w[:, body_id] + torch.cross(data.body_link_ang_vel_w[:, body_id], lever, dim=1)
                self._eval_snapshot[f'foot/{index}/contact_point_valid'] = finite
                self._eval_snapshot[f'foot/{index}/slip_m_s'] = velocity[:, :2].norm(dim=1)
                self._eval_snapshot[f'foot/{index}/link_speed_m_s'] = data.body_link_lin_vel_w[:, body_id, :2].norm(dim=1)
                for label, points in (('exact', self._eval_foot_vertices[index]), ('bbox', self._eval_foot_corners[index])):
                    q = quaternion[:, None, :].expand(-1, len(points), -1)
                    local = points[None, :, :].expand(self.num_envs, -1, -1)
                    world = quat_apply(q.reshape(-1,4), local.reshape(-1,3)).reshape(self.num_envs, len(points), 3) + position[:, None, :]
                    self._eval_snapshot[f'foot/{index}/{label}_sole_height_m'] = world[:, :, 2].amin(dim=1) - self.scene.env_origins[:, 2]
            for index, sensor in enumerate(self._knee_sensors):
                name = sensor.body_names[0]
                self._eval_snapshot[f'knee_force_n/{name}'] = forces[:, index // self._knee_bodies_per_side, index % self._knee_bodies_per_side].clone()


        if args_cli.diagnose:
            from humanoid_diagnostics import capture_state
            self._diagnostic_last_state = capture_state(
                self, fallen_height, fallen_orientation, knee_grounded, time_out, standing_drift
            )
        if args_cli.play_debug and terminated[0] and self.episode_length_buf[0] > 0:
            print(
                f"RESET step={self.episode_length_buf[0].item()} "
                f"height={base_height[0].item():.4f} "
                f"gravity_z={self.robot.data.projected_gravity_b[0, 2].item():.4f} "
                f"height_fail={fallen_height[0].item()} tilt_fail={fallen_orientation[0].item()} "
                f"knee_fail={knee_grounded[0].item()} "
                f"knee_forces={forces[0].amax(dim=1).tolist()} "
                f"body_min_z={self.robot.data.body_pos_w[0, :, 2].min().item():.4f}", flush=True,
            )
            debug_forces = self._debug_contacts.data.net_forces_w[0].norm(dim=-1)
            print("RESET CONTACTS:", [
                (self._debug_contacts.body_names[i], round(debug_forces[i].item(), 2))
                for i in (debug_forces > self.cfg.knee_contact_force_threshold).nonzero().flatten().tolist()
            ], flush=True)

        return (
            terminated,
            time_out,
        )

    # =========================================================================
    # Reset
    # =========================================================================

    def _reset_idx(
        self,
        env_ids: Sequence[int] | None,
    ):

        if env_ids is None:
            env_ids = self.robot._ALL_INDICES

        super()._reset_idx(
            env_ids
        )

        # ---------------------------------------------------------------------
        # Joint reset
        # ---------------------------------------------------------------------

        joint_pos = (
            self.robot.data.default_joint_pos[
                env_ids
            ].clone()
        )

        joint_vel = (
            self.robot.data.default_joint_vel[
                env_ids
            ].clone()
        )

        # Nominal stance matches the FK collision geometry used for START_HEIGHT.
        # Random offsets would invalidate the contact-height calculation.
        limits = self.robot.data.soft_joint_pos_limits[env_ids]
        joint_pos = joint_pos.clamp(min=limits[..., 0], max=limits[..., 1])

        # ---------------------------------------------------------------------
        # Root reset
        # ---------------------------------------------------------------------

        root_state = (
            self.robot.data.default_root_state[
                env_ids
            ].clone()
        )

        root_state[:, :3] += (
            self.scene.env_origins[
                env_ids
            ]
        )

        # ---------------------------------------------------------------------
        # Simulationへ反映
        # ---------------------------------------------------------------------

        self.robot.write_root_pose_to_sim(
            root_state[:, :7],
            env_ids,
        )

        self.robot.write_root_velocity_to_sim(
            root_state[:, 7:],
            env_ids,
        )

        self.robot.write_joint_state_to_sim(
            joint_pos,
            joint_vel,
            None,
            env_ids,
        )

        # Scene writes targets immediately after reset; discard previous commands.
        self.robot.set_joint_position_target(joint_pos, env_ids=env_ids)
        self.robot.set_joint_velocity_target(torch.zeros_like(joint_vel), env_ids=env_ids)
        self.robot.set_joint_effort_target(self._nominal_effort[env_ids], joint_ids=self._joint_ids, env_ids=env_ids)

        self.actions[
            env_ids
        ] = 0.0

        self.previous_actions[
            env_ids
        ] = 0.0
        self._knee_contact[env_ids] = False
        self._knee_contact_time[env_ids] = 0.0
        self.raw_actions[env_ids] = 0.0
        self.previous_raw_actions[env_ids] = 0.0
        self._joint_targets[env_ids] = joint_pos[:, self._joint_ids]
        self._foot_contact[env_ids] = False
        self._transfer_age[env_ids] = 0.0
        self._transfer_pending[env_ids] = False
        self._support_average[env_ids] = .5
        self._support_elapsed[env_ids] = 0
        self._last_qualified_side[env_ids] = -1
        self._foot_air_time[env_ids] = 0.0
        self._touchdown_air_time[env_ids] = 0.0
        self._alternating_touchdown[env_ids] = False
        self._last_touchdown[env_ids] = -1
        self._gait_phase[env_ids] = (torch.rand(len(env_ids), device=self.device)
                                     if self.cfg.task_mode in ("walk", "march", "g1") else 0.0)
        self._previous_joint_velocity[env_ids] = joint_vel[:, self._joint_ids]
        self._joint_acceleration[env_ids] = 0.0
        self._swing_foot_origin[env_ids] = 0.0
        self._swing_base_origin[env_ids] = 0.0
        self._swing_started[env_ids] = False
        self._foot_forward_advance[env_ids] = 0.0
        self._body_forward_advance[env_ids] = 0.0
        self._foot_advance_delta[env_ids] = 0.0
        self._landing_lead[env_ids] = 0.0
        self._episode_heading[env_ids] = planar_heading(root_state[:, 3:7])
        if self.cfg.task_mode == "g1":
            self._episode_heading[env_ids] *= self.cfg.forward_axis_sign
        self._previous_root_pos[env_ids] = root_state[:, :3]
        self._episode_start_pos[env_ids] = root_state[:, :3]
        if self.cfg.task_mode == "march":
            from isaaclab.utils.math import quat_apply
            quat = root_state[:, None, 3:7].expand(-1, 2, -1)
            feet = self._march_nominal_feet.unsqueeze(0).expand(len(env_ids), -1, -1)
            self._march_foot_start[env_ids] = root_state[:, None, :3] + quat_apply(
                quat.reshape(-1, 4), feet.reshape(-1, 3)).reshape(len(env_ids), 2, 3)

        self._forward_displacement[env_ids] = 0.0
        if hasattr(self,'_landing_task'):
            self._landing_task.reset(env_ids)


# =============================================================================
# PPO configuration for the installed RSL-RL ActorCritic API
# =============================================================================

def create_runner_cfg():
    return {
        "num_steps_per_env": 24 if args_cli.task == "g1" else 48,
        "save_interval": 25 if args_cli.stability_refine else 50,
        "obs_groups": {"policy": ["policy"], "critic": ["policy"]},
        "logger": "tensorboard",
        "policy": {
            "class_name": "ActorCritic",
            "actor_hidden_dims": [512, 256, 128] if args_cli.task == "g1" else [256, 128, 64],
            "critic_hidden_dims": [512, 256, 128] if args_cli.task == "g1" else [256, 128, 64],
            "activation": "elu",
            "actor_obs_normalization": args_cli.task in ("stand", "march"),
            "critic_obs_normalization": args_cli.task in ("stand", "march"),
            "init_noise_std": 1.0 if args_cli.task == "g1" else 0.20 if args_cli.task in ("stand", "march") else 0.5,
            "noise_std_type": "log",
        },
        "algorithm": {
            "class_name": "PPO",
            "learning_rate": 5e-6 if args_cli.recovery_refine else 1e-5 if args_cli.stability_refine else 3.0e-5 if args_cli.conservative_refine else 1.0e-3 if args_cli.task == "g1" else 1.0e-4 if args_cli.task in ("stand", "march") else 3.0e-4,
            "num_learning_epochs": 2 if args_cli.conservative_refine else 5,
            "num_mini_batches": 4,
            "schedule": "fixed" if args_cli.conservative_refine or args_cli.task in ("stand", "march") else "adaptive",
            "value_loss_coef": 0.5 if args_cli.task in ("stand", "march") else 1.0,
            "clip_param": 0.1 if args_cli.conservative_refine else 0.2,
            "use_clipped_value_loss": True,
            "desired_kl": 0.01,
            "entropy_coef": 0.0005 if args_cli.stability_refine else 0.001 if args_cli.conservative_refine else 0.002 if args_cli.task in ("stand", "march") else 0.01,
            "gamma": 0.99,
            "lam": 0.95,
            "max_grad_norm": 1.0,
            "normalize_advantage_per_mini_batch": False,
            "rnd_cfg": None,
            "symmetry_cfg": None,
        },
    }


# =============================================================================
# Main
# =============================================================================

def validate_checkpoint(checkpoint, env):
    """Reject incompatible task, nominal posture, mass or input dimensions."""
    metadata_path = checkpoint.parent / "task_config.json"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text())
        if args_cli.task == "stand" and metadata.get("task_version") != "stand_v2":
            raise ValueError("This standing checkpoint predates observation/reward normalization; train stand_v2 instead")
        trained_task = metadata.get("task_mode", "walk")
        if trained_task != args_cli.task:
            raise ValueError(f"Checkpoint task is {trained_task}; use --task {trained_task}")
        if args_cli.task == 'g1' and metadata.get('g1_profile', 'baseline') != args_cli.g1_profile:
            raise ValueError('Checkpoint reward profile differs; choose its original --g1_profile or train fresh')
        if args_cli.task == 'g1' and metadata.get('physical_front_axis', '-X') != args_cli.forward_axis:
            raise ValueError('Checkpoint forward direction differs. Replay its original direction or train fresh.')
        if bool(metadata.get('line_refine_walk',False)) != args_cli.line_refine_walk:
            raise ValueError('Checkpoint line refinement variant differs')
        if bool(metadata.get('pace_walk',False)) != args_cli.pace_walk:
            raise ValueError('Checkpoint pace reward variant differs')
        if bool(metadata.get('recenter_walk',False)) != args_cli.recenter_walk:
            raise ValueError('Checkpoint recenter reward variant differs')
        if bool(metadata.get('robust_walk',False)) != args_cli.robust_walk:
            raise ValueError('Checkpoint robustness/reset variant differs')
        if bool(metadata.get('track_line',False)) != args_cli.track_line:
            raise ValueError('Checkpoint line-walking variant differs')
        if bool(metadata.get('straight_walk',False)) != args_cli.straight_walk:
            raise ValueError('Checkpoint straight-walking reward variant differs')
        trained_pose = metadata.get("nominal_joint_positions_rad", {name: 0.0 for name in CONTROLLED_JOINTS})
        if any(abs(trained_pose[name] - NOMINAL_JOINT_POS[name]) > 1e-5 for name in CONTROLLED_JOINTS):
            raise ValueError("Checkpoint was trained with a different standing pose. Retrain or select its original --stance_file.")
    if metadata_path.is_file() and "model_total_mass_kg" in metadata:
        actual_mass = float(env.unwrapped.robot.root_physx_view.get_masses()[0].sum().item())
        if abs(metadata["model_total_mass_kg"] - actual_mass) > 1e-4:
            raise ValueError("Checkpoint model mass differs from the current model; retraining is required")
    saved = torch.load(str(checkpoint), weights_only=False, map_location="cpu")
    actor_input = saved["model_state_dict"]["actor.0.weight"].shape[1]
    if actor_input != env.unwrapped.cfg.observation_space:
        raise ValueError(
            f"Checkpoint uses {actor_input} observations; this task needs "
            f"{env.unwrapped.cfg.observation_space}. Retrain with the new gait observations."
        )
    del saved


def play_policy(env):
    """Load a checkpoint and replay deterministic actions at simulation speed."""
    if args_cli.checkpoint:
        checkpoint = Path(args_cli.checkpoint).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    else:
        root = Path(args_cli.log_dir).expanduser()
        runs = sorted((p for p in root.iterdir() if p.is_dir()), reverse=True) if root.is_dir() else []
        checkpoint = None
        for run in runs:
            models = [p for p in run.glob("model_*.pt") if p.stem.removeprefix("model_").isdigit()]
            if models:
                checkpoint = max(models, key=lambda p: int(p.stem.removeprefix("model_")))
                break
        if checkpoint is None:
            raise FileNotFoundError(f"No model_*.pt found in {root}. Specify --checkpoint.")

    runner = OnPolicyRunner(env, create_runner_cfg(), log_dir=None, device=env.device)
    if args_cli.g1_profile=='compact':
        from humanoid_compact_handoff_task import configure_compact_policy
        configure_compact_policy(runner)
    if args_cli.g1_profile in ('loadshift','twostep','fourstep','sustain'):
        from humanoid_loadshift_task import configure_loadshift_policy
        configure_loadshift_policy(runner)
    validate_checkpoint(checkpoint, env)
    runner.load(str(checkpoint), load_optimizer=False, map_location=env.device)
    policy = runner.get_inference_policy(device=env.device)
    print(f"Replaying checkpoint: {checkpoint}", flush=True)
    print("Close the window or press Ctrl+C to stop.", flush=True)
    print(f"Robot fixed base: {env.unwrapped.robot.is_fixed_base}", flush=True)
    if not args_cli.headless:
        sim = env.unwrapped.sim
        print(f"Playback GUI: has_gui={sim.has_gui()}, render_mode={sim.render_mode}", flush=True)
        sim.set_render_mode(sim.RenderMode.FULL_RENDERING)
        sim.render()
    obs = env.get_observations()
    step_count = 0
    evaluation_samples = []
    with torch.inference_mode():
        while simulation_app.is_running():
            started = time.perf_counter()
            if not args_cli.headless:
                x, y, z = env.unwrapped.robot.data.root_pos_w[0].tolist()
                env.unwrapped.sim.set_camera_view(
                    eye=(.15,-1.1,.55) if args_cli.fixed_camera else (x + .9, y - 1.0, z + .55) if args_cli.g1_profile in ("landing","lift","grip","settle","grounded","advance","catch","transfer","steady","handoff","compact","loadshift","twostep","fourstep","sustain") else (x + 3.0, y + 3.0, z + 1.5), target=(.15,0.,.30) if args_cli.fixed_camera else (x, y, z)
                )
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            step_count += 1
            if args_cli.eval_report:
                evaluation_samples.append({key: value[0].item() for key, value in env.unwrapped._eval_snapshot.items()})
            if args_cli.play_debug and (step_count == 1 or step_count % 120 == 0):
                robot = env.unwrapped.robot
                ids = env.unwrapped._joint_ids
                print(
                    f"PLAY step={step_count} "
                    f"pos={robot.data.root_pos_w[0].tolist()} "
                    f"vel={robot.data.root_lin_vel_b[0].tolist()} "
                    f"action={actions[0].tolist()} "
                    f"joint_pos={robot.data.joint_pos[0, ids].tolist()} "
                    f"done={dones[0].item()}", flush=True,
                )
            if args_cli.play_steps and step_count >= args_cli.play_steps:
                break
            remaining = env.unwrapped.step_dt - (time.perf_counter() - started)
            if remaining > 0:
                time.sleep(remaining)
    if args_cli.eval_report:
        if args_cli.task == 'g1':
            from humanoid_policy_evaluation import summarize_walking_evaluation
            report = summarize_walking_evaluation(evaluation_samples, env.unwrapped.step_dt)
        else:
            from humanoid_stand_rewards import summarize_evaluation
            report = summarize_evaluation(evaluation_samples, env.unwrapped.step_dt)
        report['task'] = args_cli.task
        report['seed'] = args_cli.seed
        report['physical_front_axis'] = args_cli.forward_axis if args_cli.task == 'g1' else '+X'
        report['action_noise'] = False
        report['initial_gait_phase_randomized'] = args_cli.task == 'g1'
        report['sole_height_mode'] = 'convex_support_vertices' if args_cli.g1_profile in ('contact', 'stride', 'balance', 'exchange', 'phase', 'landing', 'lift', 'grip', 'settle', 'grounded', 'advance', 'catch', 'transfer', 'steady', 'handoff', 'compact', 'loadshift', 'twostep', 'fourstep', 'sustain') else 'legacy_bbox'
        report["checkpoint"] = str(checkpoint)
        path = Path(args_cli.eval_report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"summary": report, "samples": evaluation_samples}, indent=2))
        print("POLICY EVALUATION:", json.dumps(report), flush=True)
    print(f"Playback finished: {step_count} steps", flush=True)


def main():

    print(
        "### 1: CREATE ENV CONFIG ###",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # Environment config
    # -------------------------------------------------------------------------

    env_cfg = Humanoid6DofEnvCfg()
    env_cfg.seed = args_cli.seed
    if args_cli.task == "g1":
        env_cfg.target_forward_velocity = 0.3
        env_cfg.action_scale = (0.25,) * 6
        env_cfg.gait_period_s = 0.8
        env_cfg.gait_stance_fraction = 0.55
        env_cfg.march_clearance_m = 0.025
        if args_cli.g1_profile in ('progress', 'contact', 'stride', 'balance', 'exchange', 'phase', 'landing', 'lift', 'grip', 'settle', 'grounded', 'advance', 'catch', 'transfer', 'steady', 'handoff', 'compact', 'loadshift', 'twostep', 'fourstep', 'sustain'):
            env_cfg.target_forward_velocity = 0.2
            env_cfg.march_clearance_m = 0.01
    if args_cli.task=='g1' and args_cli.g1_profile in ('landing','lift','grip','settle','grounded','advance','catch','transfer','steady','handoff','compact','loadshift','twostep','fourstep','sustain'):
        env_cfg.episode_length_s=4. if args_cli.g1_profile in ('grounded','advance','catch','transfer','steady','handoff','compact','loadshift','twostep','fourstep','sustain') else 2.
    if args_cli.task=='g1' and args_cli.g1_profile in ('advance','catch','transfer','steady','handoff','compact','loadshift','twostep','fourstep','sustain'):
        env_cfg.target_forward_velocity=.05
    if args_cli.task=='g1' and args_cli.g1_profile in ('loadshift','twostep','fourstep','sustain'):
        env_cfg.action_scale=(.6,.6,.25,.25,.25,.25)
        env_cfg.target_forward_velocity=0.
    if args_cli.task=='g1' and args_cli.g1_profile in ('fourstep','sustain'):
        env_cfg.episode_length_s=6.
    if args_cli.task == "walk":
        # Reach up to 45-degree swing flexion from the current nominal pose.
        env_cfg.action_scale = (0.18, 0.18, 0.45, 0.45, 0.70, 0.70)
    if args_cli.task == "march":
        env_cfg.target_forward_velocity = 0.0
        env_cfg.action_scale = (0.15, 0.15, 0.30, 0.30, 0.65, 0.65)
        env_cfg.gait_period_s = 1.0
        env_cfg.gait_stance_fraction = 0.60
        env_cfg.max_target_speed = 2.5
    if args_cli.task == "stand":
        env_cfg.target_forward_velocity = 0.0
        env_cfg.action_scale = (0.12, 0.12, 0.20, 0.20, 0.20, 0.20)
        env_cfg.action_filter_alpha = 0.35
        env_cfg.max_target_speed = 1.5
    if args_cli.play and args_cli.checkpoint:
        # Preserve each run's control amplitude when replaying older policies.
        config_path = Path(args_cli.checkpoint).expanduser().resolve().parent / "task_config.json"
        if config_path.is_file():
            replay_config = json.loads(config_path.read_text())
            if replay_config.get('horizon_curriculum'):
                horizon = replay_config['episode_length_s']
                if not math.isfinite(horizon) or not 6 <= horizon <= (120 if args_cli.robust_walk else 60 if args_cli.track_line else 30):
                    raise ValueError('Invalid saved sustain horizon')
                env_cfg.episode_length_s = horizon
            saved_scale = replay_config.get("action_scale")
            if saved_scale is not None:
                if len(saved_scale) != 6 or not all(math.isfinite(x) and 0 <= x <= 1.5 for x in saved_scale):
                    raise ValueError("Checkpoint contains invalid action scales")
                env_cfg.action_scale = tuple(saved_scale)
    if args_cli.hip_pitch_action_scale is not None:
        scales = list(env_cfg.action_scale)
        for name in ("left_leg_joint2", "right_leg_joint2"):
            scales[CONTROLLED_JOINTS.index(name)] = args_cli.hip_pitch_action_scale
        env_cfg.action_scale = tuple(scales)
    print(f"Residual joint command amplitudes (rad): {env_cfg.action_scale}", flush=True)
    if args_cli.task == 'g1':
        print(f'G1 forward axis: {args_cli.forward_axis}; sign={env_cfg.forward_axis_sign}; target={env_cfg.target_forward_velocity} m/s', flush=True)
    if args_cli.diagnose:
        import copy
        env_cfg.sim.dt = 1.0 / args_cli.diagnostic_physics_hz
        env_cfg.decimation = args_cli.diagnostic_physics_hz // 60
        env_cfg.sim.render_interval = env_cfg.decimation
        env_cfg.robot_cfg = copy.deepcopy(env_cfg.robot_cfg)
        motor_cfg = env_cfg.robot_cfg.actuators["legs"]
        if args_cli.diagnostic_kp is not None: motor_cfg.stiffness = args_cli.diagnostic_kp
        if args_cli.diagnostic_kd is not None: motor_cfg.damping = args_cli.diagnostic_kd

    env_cfg.scene.num_envs = (
        args_cli.num_envs
    )

    if args_cli.device is not None:
        env_cfg.sim.device = (
            args_cli.device
        )

    # -------------------------------------------------------------------------
    # Environment
    # -------------------------------------------------------------------------

    print(
        "### 2: CREATE ENVIRONMENT ###",
        flush=True,
    )

    env = Humanoid6DofEnv(
        cfg=env_cfg,
    )

    try:
        print(
            "### 3: ENVIRONMENT CREATED ###",
            flush=True,
        )

        # -------------------------------------------------------------------------
        # RSL-RL Wrapper
        # -------------------------------------------------------------------------

        env = RslRlVecEnvWrapper(
            env,

            # Policy出力
            clip_actions=1.0,
        )

        print(
            "### 4: ENVIRONMENT WRAPPED ###",
            flush=True,
        )

        # -------------------------------------------------------------------------
        # RSL-RL config
        # -------------------------------------------------------------------------

        if args_cli.diagnose:
            from humanoid_diagnostics import run_zero_action_checks
            run_zero_action_checks(env, simulation_app, args_cli, USD_PATH)
            return
        if args_cli.play:
            play_policy(env)
            return

        runner_cfg = create_runner_cfg()
        if args_cli.task=='g1' and args_cli.g1_profile in ('landing','lift','grip','settle','grounded','advance','catch','transfer','steady','handoff','compact','loadshift','twostep','fourstep','sustain'):
            runner_cfg['policy']['init_noise_std']=.5
            runner_cfg['algorithm']['entropy_coef']=.005
        if args_cli.task=='g1' and args_cli.g1_profile in ('grip','settle','grounded','advance','catch','transfer','steady','handoff','compact','loadshift','twostep','fourstep','sustain'):
            runner_cfg['algorithm']['symmetry_cfg']={
                'use_data_augmentation':False,'use_mirror_loss':True,
                'data_augmentation_func':'humanoid_grip_task:grip_symmetry_augmentation',
                'mirror_loss_coeff':.05}
            if args_cli.g1_profile in ('transfer','steady','handoff','compact','loadshift','twostep','fourstep','sustain'):
                runner_cfg['algorithm']['symmetry_cfg']['data_augmentation_func']='humanoid_load_transfer_task:transfer_symmetry_augmentation'
            if args_cli.g1_profile in ('handoff','compact','loadshift','twostep','fourstep','sustain'):
                runner_cfg['algorithm']['symmetry_cfg']['data_augmentation_func']='humanoid_handoff_task:handoff_symmetry_augmentation'
            if args_cli.g1_profile=='loadshift':
                runner_cfg['policy']['init_noise_std']=.35
                runner_cfg['algorithm']['symmetry_cfg']['data_augmentation_func']='humanoid_loadshift_task:loadshift_symmetry_augmentation'
            if args_cli.g1_profile in ('twostep','fourstep','sustain'):
                runner_cfg['algorithm']['symmetry_cfg']['data_augmentation_func']='humanoid_two_step_task:two_step_symmetry_augmentation'
            if args_cli.g1_profile=='sustain':
                runner_cfg['algorithm']['symmetry_cfg']['data_augmentation_func']='humanoid_sustain_task:sustain_symmetry_augmentation'
                if args_cli.track_line:
                    runner_cfg['algorithm']['symmetry_cfg']['data_augmentation_func']='humanoid_line_walk_task:line_symmetry_augmentation'
            if args_cli.g1_profile=='catch':
                runner_cfg['algorithm']['symmetry_cfg']['data_augmentation_func']='humanoid_support_catch_task:catch_symmetry_augmentation'
            if args_cli.g1_profile=='settle':
                runner_cfg['algorithm']['symmetry_cfg']['data_augmentation_func']='humanoid_landing_settle_task:settle_symmetry_augmentation'

        # -------------------------------------------------------------------------
        # Logging
        # -------------------------------------------------------------------------

        log_root = args_cli.log_dir

        run_name = datetime.now().strftime(
            "%Y-%m-%d_%H-%M-%S_%f"
        )

        log_dir = os.path.join(
            log_root,
            run_name,
        )

        os.makedirs(
            log_dir,
            exist_ok=True,
        )

        metadata = {
            "resume_from": args_cli.resume_checkpoint,
            "actor_initialized_from": str(Path(args_cli.initialize_actor).resolve()) if args_cli.initialize_actor else None,
            "model_total_mass_kg": float(env.unwrapped.robot.root_physx_view.get_masses()[0].sum().item()),
            "task_version": {"stand": "stand_v2", "walk": "walk_v4", "march": "march_v1", "g1": experiment_name if args_cli.task == "g1" else "g1_walk_v1"}[args_cli.task],
            "task_mode": args_cli.task,
            "swing_knee_shaping": {"peak_deg": 45.0, "edge_deg": 10.0,
                                    "sigma_deg": 15.0, "weight": 0.6,
                                    "requires": "scheduled single-support swing, forward motion, upright, height>=0.30m"},
            "reward_time_scaling": "rates_times_dt_plus_touchdown_events" if args_cli.task == "g1" and args_cli.g1_profile in ("progress", "contact", "stride", "balance", "exchange", "phase", "landing", "lift", "grip", "settle", "grounded", "advance", "catch", "transfer", "steady", "handoff", "compact", "loadshift", "twostep", "fourstep", "sustain") else "rates_times_dt" if args_cli.task == "g1" else "rates_times_dt_with_event_termination" if args_cli.task in ("stand", "march") else "per_step",
            "observation_normalization": args_cli.task in ("stand", "march"),
            "model_usd": USD_PATH,
            "body_mass_properties_assumption": "approved_snapshot_copied_current_mass_COM_inertia" if args_cli.task == "g1" else "uniform_surface_density_thin_shell" if Path(USD_PATH).name == "humanoid_6dof_stand.usda" else "original",
            "observation_space": env_cfg.observation_space,
            "motor_driver": args_cli.motor_driver, "seed": args_cli.seed,
            "initial_pitch_deg": args_cli.initial_pitch_deg,
            "nominal_joint_positions_rad": NOMINAL_JOINT_POS,
            "standing_gravity_compensation_nm": NOMINAL_GRAVITY_COMP,
            "stance_file": args_cli.stance_file,
            "initial_waist_height_m": START_HEIGHT,
            "initial_foot_clearance_m": 0.001,
            "controlled_joints": CONTROLLED_JOINTS,
            "gait_period_s": env_cfg.gait_period_s,
            "target_forward_velocity": env_cfg.target_forward_velocity,
            "action_scale": env_cfg.action_scale,
            "action_filter_alpha": env_cfg.action_filter_alpha,
            "max_target_speed": env_cfg.max_target_speed,
            "min_step_advance_m": env_cfg.min_step_advance_m,
            "target_step_advance_m": env_cfg.target_step_advance_m,
            "min_step_body_advance_m": env_cfg.min_step_body_advance_m,
            "min_landing_lead_m": env_cfg.min_landing_lead_m,
            "pd_gains": {"stiffness": 60.0, "damping": 0.2},
            "physics_dt": env_cfg.sim.dt,
            "decimation": env_cfg.decimation,
        }
        if args_cli.task == "g1":
            model_record_path = Path(USD_PATH).resolve().parent.parent / "MODEL.json"
            model_record = json.loads(model_record_path.read_text())
            Path(log_dir, "model_snapshot.json").write_text(model_record_path.read_text())
            knee_record = {'source_model': str(model_record_path), 'knees': {
                name: {'lower_rad': math.radians(values['lower_deg']),
                       'upper_rad': math.radians(values['upper_deg'])}
                for name, values in model_record['joint_limits'].items() if name.endswith('leg_joint18')}}
            Path(log_dir, 'knee_limits.json').write_text(json.dumps(knee_record, indent=2))
        else:
            knee_limits_path = Path(__file__).resolve().parents[1] / "logs/diagnostics/knee_limits/estimate.json"
            if knee_limits_path.is_file():
                Path(log_dir, "knee_limits.json").write_text(knee_limits_path.read_text())
        if args_cli.task == "g1":
            from humanoid_g1_rewards import WEIGHTS, REFERENCE_COMMIT
            if args_cli.g1_profile in ('progress', 'contact', 'stride', 'balance', 'exchange', 'phase', 'landing', 'lift', 'grip', 'settle', 'grounded', 'advance', 'catch', 'transfer', 'steady', 'handoff', 'compact', 'loadshift', 'twostep', 'fourstep', 'sustain'):
                from humanoid_g1_progress_rewards import WEIGHTS, EVENT_WEIGHTS
                if args_cli.g1_profile in ('contact', 'stride', 'balance', 'exchange', 'phase', 'landing', 'lift', 'grip', 'settle', 'grounded', 'advance', 'catch', 'transfer', 'steady', 'handoff', 'compact', 'loadshift', 'twostep', 'fourstep', 'sustain'):
                    from humanoid_g1_contact_rewards import WEIGHTS, CONTACT_SETTINGS
                    if args_cli.g1_profile == 'stride':
                        from humanoid_g1_stride_rewards import WEIGHTS, CONTACT_SETTINGS, EVENT_WEIGHTS
                        Path(log_dir, 'stride_reward_source.py').write_text(Path(__file__).with_name('humanoid_g1_stride_rewards.py').read_text())
                    if args_cli.g1_profile == 'balance':
                        from humanoid_g1_balance_rewards import WEIGHTS, CONTACT_SETTINGS, EVENT_WEIGHTS
                        Path(log_dir, 'balance_reward_source.py').write_text(Path(__file__).with_name('humanoid_g1_balance_rewards.py').read_text())
                    if args_cli.g1_profile in ('exchange','phase'):
                        from humanoid_g1_exchange_rewards import WEIGHTS, CONTACT_SETTINGS, EVENT_WEIGHTS
                        Path(log_dir, 'exchange_reward_source.py').write_text(Path(__file__).with_name('humanoid_g1_exchange_rewards.py').read_text())
                    if args_cli.g1_profile == 'phase':
                        from humanoid_g1_phase_rewards import WEIGHTS, CONTACT_SETTINGS, EVENT_WEIGHTS
                        Path(log_dir, 'phase_reward_source.py').write_text(Path(__file__).with_name('humanoid_g1_phase_rewards.py').read_text())
                    metadata['contact_reward_settings'] = CONTACT_SETTINGS
                    metadata['sole_support_vertex_counts'] = env.unwrapped._g1_sole_support_counts
                    metadata['sole_support_height_validation_max_error_m'] = env.unwrapped._g1_support_height_error
                    Path(log_dir, 'contact_reward_source.py').write_text(Path(__file__).with_name('humanoid_g1_contact_rewards.py').read_text())
                    Path(log_dir, 'sole_geometry_source.py').write_text(Path(__file__).with_name('humanoid_sole_geometry.py').read_text())
                metadata['event_reward_weights'] = EVENT_WEIGHTS
                metadata['event_rewards_scaled_by_dt'] = False
                Path(log_dir, 'progress_reward_source.py').write_text(Path(__file__).with_name('humanoid_g1_progress_rewards.py').read_text())
            metadata['g1_profile'] = args_cli.g1_profile
            for unused in ('swing_knee_shaping', 'min_step_advance_m', 'target_step_advance_m',
                           'min_step_body_advance_m', 'min_landing_lead_m'):
                metadata.pop(unused, None)
            metadata.update({'reward_reference_commit': REFERENCE_COMMIT, 'reward_weights': WEIGHTS,
                             'physical_front_axis': args_cli.forward_axis, 'forward_axis_sign': env_cfg.forward_axis_sign, 'fresh_training': args_cli.resume_checkpoint is None and args_cli.initialize_actor is None,
                             'legacy_reward_terms_used': False})
            Path(log_dir, 'g1_reward_source.py').write_text(Path(__file__).with_name('humanoid_g1_rewards.py').read_text())
            Path(log_dir, 'g1_frames_source.py').write_text(Path(__file__).with_name('humanoid_g1_frames.py').read_text())
            Path(log_dir, 'g1_reference.json').write_text(Path(__file__).resolve().parents[1].joinpath('experiments', experiment_name, 'reference.json').read_text())
        if args_cli.task=='g1' and args_cli.g1_profile in ('landing','lift','grip','settle','grounded','advance','catch','transfer','steady','handoff','compact','loadshift','twostep','fourstep','sustain'):
            from humanoid_landing_task import SETTINGS, WEIGHTS, EVENT_WEIGHTS
            if args_cli.g1_profile == 'lift':
                from humanoid_landing_lift_task import SETTINGS, WEIGHTS, EVENT_WEIGHTS
                Path(log_dir,'landing_lift_task_source.py').write_text(Path(__file__).with_name('humanoid_landing_lift_task.py').read_text())
            if args_cli.g1_profile in ('grip','settle','grounded','advance','catch','transfer','steady','handoff','compact','loadshift','twostep','fourstep','sustain'):
                from humanoid_grip_task import SETTINGS, WEIGHTS, EVENT_WEIGHTS, MATERIAL
                metadata['contact_material']=MATERIAL
                metadata['sole_material_readback']=env.unwrapped._landing_task.material_readback
                metadata['symmetry_settings']={k:v for k,v in runner_cfg['algorithm']['symmetry_cfg'].items() if k!='_env'}
                Path(log_dir,'grip_task_source.py').write_text(Path(__file__).with_name('humanoid_grip_task.py').read_text())
                Path(log_dir,'landing_lift_task_source.py').write_text(Path(__file__).with_name('humanoid_landing_lift_task.py').read_text())
            if args_cli.g1_profile=='settle':
                from humanoid_landing_settle_task import SETTINGS, WEIGHTS, EVENT_WEIGHTS
                Path(log_dir,'landing_settle_task_source.py').write_text(Path(__file__).with_name('humanoid_landing_settle_task.py').read_text())
            if args_cli.g1_profile in ('grounded','advance','catch','transfer','steady','handoff','compact','loadshift','twostep','fourstep','sustain'):
                from humanoid_grounded_walk_task import SETTINGS, WEIGHTS, EVENT_WEIGHTS
                metadata['support_during_learning']=False
                Path(log_dir,'grounded_walk_task_source.py').write_text(Path(__file__).with_name('humanoid_grounded_walk_task.py').read_text())
                Path(log_dir,'grounded_preparation_source.py').write_text(Path(__file__).with_name('humanoid_grounded_start.py').read_text())
            if args_cli.g1_profile in ('advance','catch','transfer','steady','handoff','compact','loadshift','twostep','fourstep','sustain'):
                from humanoid_forward_walk_task import SETTINGS, WEIGHTS, EVENT_WEIGHTS
                Path(log_dir,'forward_walk_task_source.py').write_text(Path(__file__).with_name('humanoid_forward_walk_task.py').read_text())
            if args_cli.g1_profile in ('catch','transfer','steady','handoff','compact','loadshift','twostep','fourstep','sustain'):
                from humanoid_support_catch_task import SETTINGS, WEIGHTS, EVENT_WEIGHTS
                Path(log_dir,'support_catch_task_source.py').write_text(Path(__file__).with_name('humanoid_support_catch_task.py').read_text())
            if args_cli.g1_profile in ('transfer','steady','handoff','compact','loadshift','twostep','fourstep','sustain'):
                from humanoid_load_transfer_task import SETTINGS, WEIGHTS, EVENT_WEIGHTS
                Path(log_dir,'load_transfer_task_source.py').write_text(Path(__file__).with_name('humanoid_load_transfer_task.py').read_text())
            if args_cli.g1_profile=='steady':
                from humanoid_steady_support_task import SETTINGS, WEIGHTS, EVENT_WEIGHTS
                Path(log_dir,'steady_support_task_source.py').write_text(Path(__file__).with_name('humanoid_steady_support_task.py').read_text())
            if args_cli.g1_profile=='handoff':
                from humanoid_handoff_task import SETTINGS, WEIGHTS, EVENT_WEIGHTS
                Path(log_dir,'handoff_task_source.py').write_text(Path(__file__).with_name('humanoid_handoff_task.py').read_text())
            if args_cli.g1_profile=='compact':
                from humanoid_compact_handoff_task import SETTINGS, WEIGHTS, EVENT_WEIGHTS
                metadata['bounded_actor_mean']=True
                Path(log_dir,'compact_handoff_task_source.py').write_text(Path(__file__).with_name('humanoid_compact_handoff_task.py').read_text())
                Path(log_dir,'handoff_task_source.py').write_text(Path(__file__).with_name('humanoid_handoff_task.py').read_text())
            if args_cli.g1_profile=='loadshift':
                from humanoid_loadshift_task import SETTINGS, WEIGHTS, EVENT_WEIGHTS
                metadata['bounded_actor_mean']=True
                metadata['task_objective']='bilateral stance to actual near-ground unilateral load support; not walking'
                metadata['reward_time_scaling']='rates_times_dt_plus_bounded_load_progress_and_terminal_events'
                for source_name in ('humanoid_loadshift_task.py','humanoid_loadshift_control.py'):
                    Path(log_dir,source_name).write_text(Path(__file__).with_name(source_name).read_text())
            if args_cli.g1_profile=='twostep':
                from humanoid_two_step_task import SETTINGS, WEIGHTS, EVENT_WEIGHTS
                metadata['bounded_actor_mean']=True
                metadata['task_objective']='two alternating forward loaded landings then 100ms receiving support'
                metadata['reward_time_scaling']='rates_times_dt_plus_loaded_step_and_terminal_events'
                for source_name in ('humanoid_two_step_task.py','humanoid_loadshift_task.py','humanoid_loadshift_control.py','humanoid_compact_handoff_task.py','humanoid_handoff_task.py'):
                    Path(log_dir,source_name).write_text(Path(__file__).with_name(source_name).read_text())
            if args_cli.g1_profile=='fourstep':
                from humanoid_four_step_task import SETTINGS, WEIGHTS, EVENT_WEIGHTS
                metadata['bounded_actor_mean']=True
                metadata['task_objective']='four alternating forward loaded landings then100ms receiving support'
                metadata['reward_time_scaling']='rates_times_dt_plus_loaded_step_progress_and_terminal_events'
                for source_name in ('humanoid_four_step_task.py','humanoid_two_step_task.py','humanoid_loadshift_task.py','humanoid_loadshift_control.py','humanoid_compact_handoff_task.py','humanoid_handoff_task.py'):
                    Path(log_dir,source_name).write_text(Path(__file__).with_name(source_name).read_text())
            if args_cli.g1_profile=='sustain':
                from humanoid_sustain_task import SETTINGS, WEIGHTS, EVENT_WEIGHTS
                metadata['bounded_actor_mean']=True
                metadata['task_objective']='6s loaded walking continuation; no goal-triggered termination'
                metadata['reward_time_scaling']='rates_times_dt_plus_loaded_steps_and_one_time_milestone'
                for source_name in ('humanoid_sustain_task.py','humanoid_four_step_task.py','humanoid_two_step_task.py','humanoid_loadshift_task.py','humanoid_loadshift_control.py','humanoid_compact_handoff_task.py','humanoid_handoff_task.py'):
                    Path(log_dir,source_name).write_text(Path(__file__).with_name(source_name).read_text())
            if args_cli.straight_walk:
                from humanoid_straight_walk_task import SETTINGS as STRAIGHT_SETTINGS
                metadata.update(straight_walk=True,straight_walk_settings=STRAIGHT_SETTINGS,
                    task_version='g1_walk_v26_straight_plusx',
                    task_objective='sustained +X walking with lateral velocity/offset and heading costs')
                Path(log_dir,'humanoid_straight_walk_task.py').write_text(Path(__file__).with_name('humanoid_straight_walk_task.py').read_text())
            if args_cli.track_line:
                from humanoid_line_walk_task import SETTINGS as LINE_SETTINGS
                metadata.update(track_line=True,line_walk_settings=LINE_SETTINGS,
                    task_version='g1_walk_v27_line_plusx',task_objective='same-speed sustained line tracking with loaded slip cost')
                Path(log_dir,'humanoid_line_walk_task.py').write_text(Path(__file__).with_name('humanoid_line_walk_task.py').read_text())
            if args_cli.robust_walk:
                from humanoid_robust_walk_task import SETTINGS as ROBUST_SETTINGS
                metadata.update(robust_walk=True,robust_walk_settings=ROBUST_SETTINGS,
                    robust_material_readback=env.unwrapped._landing_task.randomized_material_readback,
                    task_version='g1_walk_v28_robust_plusx',
                    task_objective='same-speed long continuation with mild material and reset variation')
                Path(log_dir,'humanoid_robust_walk_task.py').write_text(Path(__file__).with_name('humanoid_robust_walk_task.py').read_text())
            if args_cli.recenter_walk:
                from humanoid_recenter_walk_task import SETTINGS as RECENTER_SETTINGS
                metadata.update(recenter_walk=True,recenter_walk_settings=RECENTER_SETTINGS,
                    task_version='g1_walk_v29_recenter_plusx',
                    task_objective='same-speed walking with inward velocity/heading reward targets and uncapped line cost')
                Path(log_dir,'humanoid_recenter_walk_task.py').write_text(Path(__file__).with_name('humanoid_recenter_walk_task.py').read_text())
            if args_cli.pace_walk:
                from humanoid_pace_walk_task import SETTINGS as PACE_SETTINGS
                metadata.update(pace_walk=True,pace_walk_settings=PACE_SETTINGS,
                    reward_weight_scope='inherited base weights;PaceWalkTask replaces speed and lateral tracking;see pace_walk_settings',
                    task_version='g1_walk_v30_pace_plusx',task_objective='track0.12m/s COM speed with damped line recovery')
                Path(log_dir,'humanoid_pace_walk_task.py').write_text(Path(__file__).with_name('humanoid_pace_walk_task.py').read_text())
            if args_cli.line_refine_walk:
                from humanoid_line_refine_task import SETTINGS as REFINE_SETTINGS
                metadata.update(line_refine_walk=True,line_refine_walk_settings=REFINE_SETTINGS,
                    reward_weight_scope='v30 pace reward plus v31 incremental line costs;see line_refine_walk_settings',
                    task_version='g1_walk_v31_line_refine_plusx',
                    task_objective='preserve v30 pace and alternating walking with modestly stronger line costs')
                Path(log_dir,'humanoid_line_refine_task.py').write_text(Path(__file__).with_name('humanoid_line_refine_task.py').read_text())
            if args_cli.conservative_refine:
                metadata.update(conservative_refine=True,
                    task_version='g1_walk_v32_conservative_refine_plusx',
                    conservative_ppo_settings={'learning_rate':3e-5,'schedule':'fixed','epochs':2,'clip_param':.1,'entropy_coef':.001,'critic_initialization':'v30 checkpoint','optimizer':'fresh'},
                    task_objective='retain v30 actor and critic; same v31 rewards with smaller fixed PPO updates')
            if args_cli.stability_refine:
                metadata.update(stability_refine=True,
                    task_version='g1_walk_v33_stability_refine_plusx',
                    task_objective='retain v32 model499 straight walking; lower fixed updates at120s horizon')
                metadata['conservative_ppo_settings'].update(learning_rate=1e-5,entropy_coef=.0005,critic_initialization='v32 model499 checkpoint')
            if args_cli.speed_refine:
                from humanoid_speed_refine_task import SETTINGS as SPEED_REFINE_SETTINGS
                metadata.update(speed_refine=True,speed_refine_settings=SPEED_REFINE_SETTINGS,
                    task_version='g1_walk_v34_speed_refine_plusx',
                    task_objective='retain v33 model499 stability and line tracking; speed reward x1.15')
                metadata['conservative_ppo_settings']['critic_initialization']='v33 model499 checkpoint'
                Path(log_dir,'humanoid_speed_refine_task.py').write_text(Path(__file__).with_name('humanoid_speed_refine_task.py').read_text())
            if args_cli.recovery_refine:
                from humanoid_recovery_refine_task import SETTINGS as RECOVERY_SETTINGS
                metadata.update(recovery_refine=True,recovery_refine_settings=RECOVERY_SETTINGS,
                    task_version='g1_walk_v35_recovery_refine_plusx',
                    task_objective='same v34 reward; focused pose15 practice and smaller updates')
                metadata['conservative_ppo_settings'].update(learning_rate=5e-6,critic_initialization='v34 model999 checkpoint')
                Path(log_dir,'humanoid_recovery_refine_task.py').write_text(Path(__file__).with_name('humanoid_recovery_refine_task.py').read_text())
            metadata['reward_weights']=WEIGHTS
            metadata['event_reward_weights']=EVENT_WEIGHTS
            if args_cli.pace_walk:
                metadata['event_reward_weights']={k:(v*.5 if k in ('first_loaded_step','second_loaded_step','third_loaded_step','fourth_loaded_step') else v) for k,v in EVENT_WEIGHTS.items()}
            metadata.pop('contact_reward_settings',None)
            metadata['episode_length_s']=env_cfg.episode_length_s
            metadata['reset_distribution']='grounded_after_support_removed' if args_cli.g1_profile in ('grounded','advance','catch','transfer','steady','handoff','compact','loadshift','twostep','fourstep','sustain') else 'real_first_landing_states'
            if args_cli.recovery_refine:
                metadata['reset_distribution']='7/8 original random bank;1/8 fixed pose15 zero yaw and velocity jitter; inherited material groups'
            metadata['max_iterations']=args_cli.max_iterations
            metadata['num_envs']=args_cli.num_envs
            bank_copy=Path(log_dir)/'landing_states.json'
            bank_copy.write_text(Path(args_cli.landing_states_file).read_text())
            metadata['landing_states_file']=str(bank_copy.resolve())
            metadata['landing_task_settings']=SETTINGS
            metadata['initial_noise_std']=.35 if args_cli.g1_profile=='loadshift' else .5
            metadata['entropy_coef']=.005
            Path(log_dir,'landing_task_source.py').write_text(Path(__file__).with_name('humanoid_landing_task.py').read_text())
        Path(log_dir, "task_config.json").write_text(json.dumps(metadata, indent=2))
        if args_cli.task == "stand":
            Path(log_dir, "body_mass_properties.json").write_text(
                Path(__file__).resolve().parents[1].joinpath("logs/diagnostics/standing_model/mass_properties.json").read_text()
            )
        Path(log_dir, "stand_reward_source.py").write_text(Path(__file__).with_name("humanoid_stand_rewards.py").read_text())
        Path(log_dir, "standing_pose.json").write_text(json.dumps({
            "joint_positions": NOMINAL_JOINT_POS,
            "gravity_compensation_nm": NOMINAL_GRAVITY_COMP,
        }, indent=2))
        Path(log_dir, "train_source.py").write_text(Path(__file__).read_text())
        if args_cli.task == "march":
            Path(log_dir, "march_reward_source.py").write_text(Path(__file__).with_name("humanoid_march_rewards.py").read_text())
            metadata["march_clearance_m"] = env_cfg.march_clearance_m
            Path(log_dir, "task_config.json").write_text(json.dumps(metadata, indent=2))
        Path(log_dir, "reward_source.py").write_text(Path(__file__).with_name("humanoid_walk_rewards.py").read_text())
        Path(log_dir, "motor_source.py").write_text(Path(__file__).with_name("gim8108_motor.py").read_text())
        Path(log_dir, "start_pose_source.py").write_text(Path(__file__).with_name("humanoid_start_pose.py").read_text())
        Path(log_dir, "kinematics_source.py").write_text(Path(__file__).with_name("humanoid_kinematics.py").read_text())

        print()
        print("======================================")
        print("TRAINING")
        print("======================================")
        print(
            "Number of envs :",
            args_cli.num_envs,
        )
        print(
            "Iterations     :",
            args_cli.max_iterations,
        )
        print(
            "Log directory  :",
            log_dir,
        )
        print("======================================")
        print()

        # -------------------------------------------------------------------------
        # Device
        # -------------------------------------------------------------------------

        runner_device = env.device

        # -------------------------------------------------------------------------
        # PPO Runner
        # -------------------------------------------------------------------------

        print(
            "### 5: CREATE PPO RUNNER ###",
            flush=True,
        )

        runner = OnPolicyRunner(
            env,
            runner_cfg,
            log_dir=log_dir,
            device=runner_device,
        )

        if args_cli.g1_profile=='compact':
            from humanoid_compact_handoff_task import configure_compact_policy
            configure_compact_policy(runner)
        if args_cli.g1_profile in ('loadshift','twostep','fourstep','sustain'):
            from humanoid_loadshift_task import configure_loadshift_policy
            configure_loadshift_policy(runner,fresh=args_cli.g1_profile=='loadshift' and not args_cli.resume_checkpoint)
        if args_cli.initialize_actor:
            from humanoid_grip_task import initialize_grip_actor
            if args_cli.g1_profile=='settle':
                from humanoid_landing_settle_task import initialize_settle_actor as initialize_grip_actor
            if args_cli.g1_profile=='advance':
                from humanoid_forward_walk_task import initialize_forward_actor as initialize_grip_actor
            if args_cli.g1_profile=='catch':
                from humanoid_support_catch_task import initialize_catch_actor as initialize_grip_actor
            if args_cli.g1_profile=='transfer':
                from humanoid_load_transfer_task import initialize_transfer_actor as initialize_grip_actor
            if args_cli.g1_profile=='steady':
                from humanoid_steady_support_task import initialize_steady_actor as initialize_grip_actor
            if args_cli.g1_profile=='handoff':
                from humanoid_handoff_task import initialize_handoff_actor as initialize_grip_actor
            if args_cli.g1_profile=='compact':
                from humanoid_compact_handoff_task import initialize_compact_actor as initialize_grip_actor
            if args_cli.g1_profile=='twostep':
                from humanoid_two_step_task import initialize_two_step_actor as initialize_grip_actor
            if args_cli.g1_profile=='fourstep':
                from humanoid_four_step_task import initialize_four_step_actor as initialize_grip_actor
            if args_cli.g1_profile=='sustain':
                from humanoid_sustain_task import initialize_sustain_actor as initialize_grip_actor
                if args_cli.track_line:
                    from humanoid_line_walk_task import initialize_line_actor as initialize_grip_actor
            copied=initialize_grip_actor(runner,args_cli.initialize_actor,USD_PATH)
            if args_cli.g1_profile in ('twostep','fourstep','sustain'):
                policy=runner.alg.policy
                std=policy.log_std.exp() if hasattr(policy,'log_std') else policy.std
                metadata['initial_noise_std']=std.detach().cpu().tolist()
                metadata['actor_source_checkpoint']=str(Path(args_cli.initialize_actor).resolve())
                metadata['actor_source_sha256']=__import__('hashlib').sha256(Path(args_cli.initialize_actor).read_bytes()).hexdigest()
                Path(log_dir,'task_config.json').write_text(json.dumps(metadata,indent=2))
            if args_cli.conservative_refine:
                runner.load(str(args_cli.initialize_actor),load_optimizer=False,map_location=env.device)
                runner.current_learning_iteration=0
                metadata['critic_initialized_from']=str(Path(args_cli.initialize_actor).resolve())
                Path(log_dir,'task_config.json').write_text(json.dumps(metadata,indent=2))
                print(f'Initialized actor AND critic from {args_cli.initialize_actor}; fresh optimizer; fixed LR={runner.alg.learning_rate}; 1500 new updates',flush=True)
            else:
                print(f'Initialized {len(copied)} actor tensors from {args_cli.initialize_actor}; critic/optimizer fresh; 1500 new updates requested',flush=True)
        if args_cli.resume_checkpoint:
            checkpoint = Path(args_cli.resume_checkpoint).expanduser().resolve()
            validate_checkpoint(checkpoint, env)
            runner.load(str(checkpoint), load_optimizer=True, map_location=env.device)
            # Saved iter is the last completed update; resume with the next one.
            runner.current_learning_iteration += 1
            print(f"Resuming from {checkpoint}; next iteration {runner.current_learning_iteration}", flush=True)
        remaining_iterations = args_cli.max_iterations - runner.current_learning_iteration
        if remaining_iterations <= 0:
            print("Requested iteration target already reached.", flush=True)
            return

        print(
            "### 6: PPO RUNNER CREATED ###",
            flush=True,
        )

        # -------------------------------------------------------------------------
        # Training
        # -------------------------------------------------------------------------

        print(
            "### 7: START TRAINING ###",
            flush=True,
        )

        if args_cli.sustain_curriculum:
            from humanoid_sustain_curriculum import learn_sustain_curriculum
            learn_sustain_curriculum(runner,env,log_dir,metadata)
        else:
            runner.learn(
                num_learning_iterations=remaining_iterations,
                init_at_random_ep_len=(args_cli.task == "walk"),
            )

        print(
            "### 8: TRAINING COMPLETE ###",
            flush=True,
        )
    finally:
        env.close()


# =============================================================================
# Run
# =============================================================================

if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
