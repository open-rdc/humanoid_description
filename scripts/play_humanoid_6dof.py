"""Replay the latest humanoid policy (or --checkpoint PATH) in Isaac Sim."""

from pathlib import Path
import runpy
import sys


if __name__ == "__main__":
    sys.argv.append("--play")
    if not any(arg == "--num_envs" or arg.startswith("--num_envs=") for arg in sys.argv[1:]):
        sys.argv.extend(["--num_envs", "1"])
    runpy.run_path(str(Path(__file__).with_name("train_humanoid_6dof.py")), run_name="__main__")
