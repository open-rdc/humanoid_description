"""Check standing stability, foot contacts and reset reasons without a policy."""
from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    sys.argv.append("--diagnose")
    if not any(x == "--num_envs" or x.startswith("--num_envs=") for x in sys.argv[1:]):
        sys.argv.extend(["--num_envs", "1"])
    runpy.run_path(str(Path(__file__).with_name("train_humanoid_6dof.py")), run_name="__main__")
