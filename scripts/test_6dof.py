import argparse
import math
import torch

from isaaclab.app import AppLauncher

# -----------------------------------------------------------------------------
# App launcher
# -----------------------------------------------------------------------------

parser = argparse.ArgumentParser()
parser.add_argument(
    "--motor_driver", choices=("GDS68", "GDZ468", "GDZ468H"), default="GDS68",
    help="GIM8108-8 driver/supply profile (default: GDS68, 48 V).",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# -----------------------------------------------------------------------------
# Isaac Lab imports
# -----------------------------------------------------------------------------

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from gim8108_motor import create_gim8108_actuator


# -----------------------------------------------------------------------------
# Robot configuration
# -----------------------------------------------------------------------------

USD_PATH = (
    "/workspace/isaaclab/data_storage/"
    "humanoid_description/usd/humanoid_6dof.usd"
)

CONTROLLED_JOINTS = [
    "left_hip_motor_joint2",
    "right_hip_motor_joint2",
    "left_leg_joint2",
    "right_leg_joint2",
    "left_leg_joint18",
    "right_leg_joint18",
]


ROBOT_CFG = ArticulationCfg(
    prim_path="/World/HumanoidRobot",

    spawn=sim_utils.UsdFileCfg(
        usd_path=USD_PATH,
        activate_contact_sensors=True,
    ),

    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 1.0),
    ),

    actuators={
        "legs": create_gim8108_actuator(CONTROLLED_JOINTS, args_cli.motor_driver),
    },
)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():

    # シミュレーション設定
    sim_cfg = sim_utils.SimulationCfg(
        dt=1.0 / 120.0,
    )

    sim = sim_utils.SimulationContext(sim_cfg)

    # 地面
    ground_cfg = sim_utils.GroundPlaneCfg()
    ground_cfg.func(
        "/World/defaultGroundPlane",
        ground_cfg,
    )

    # ライト
    light_cfg = sim_utils.DomeLightCfg(
        intensity=3000.0,
    )
    light_cfg.func(
        "/World/Light",
        light_cfg,
    )

    # ロボット生成
    robot = Articulation(ROBOT_CFG)

    # シミュレーション初期化
    sim.reset()

    # -------------------------------------------------------------------------
    # Joint確認
    # -------------------------------------------------------------------------

    print("\n===== ALL JOINTS =====")
    print(robot.joint_names)

    joint_ids, joint_names = robot.find_joints(
        CONTROLLED_JOINTS
    )

    print("\n===== CONTROLLED JOINTS =====")
    print("Joint IDs :", joint_ids)
    print("Joint Names :", joint_names)

    # -------------------------------------------------------------------------
    # 動作確認
    # -------------------------------------------------------------------------

    # 6関節の初期角度
    target_pos = robot.data.default_joint_pos[:, joint_ids].clone()

    step_count = 0

    # 1関節あたり約3秒
    # 120 Hz × 3秒 = 360 step
    steps_per_joint = 360

    while simulation_app.is_running():

        # 現在動かす関節番号
        current_index = (
            step_count // steps_per_joint
        ) % len(joint_ids)

        # 0 ～ 1 の位相
        phase = (
            step_count % steps_per_joint
        ) / steps_per_joint

        # ±0.25 rad（約±14.3°）
        angle = 0.25 * math.sin(
            2.0 * math.pi * phase
        )

        # 全関節を一旦初期位置へ
        target_pos[:] = robot.data.default_joint_pos[:, joint_ids]

        # 選択中の1関節だけ動かす
        target_pos[:, current_index] += angle

        # 位置目標を設定
        robot.set_joint_position_target(
            target_pos,
            joint_ids=joint_ids,
        )

        # 関節が切り替わった時だけ表示
        if step_count % steps_per_joint == 0:
            print(
                f"\nMoving joint: "
                f"{joint_names[current_index]} "
                f"(ID={joint_ids[current_index]})"
            )

        # シミュレーションへ書き込み
        robot.write_data_to_sim()

        # 1 step進める
        sim.step()

        # データ更新
        robot.update(
            sim.get_physics_dt()
        )

        step_count += 1


# -----------------------------------------------------------------------------
# Run
# -----------------------------------------------------------------------------

if __name__ == "__main__":

    main()

    simulation_app.close()