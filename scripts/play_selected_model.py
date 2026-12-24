"""Replay the selected v35 policy using checkout-local metadata.

Run with Isaac Sim's Python. --prepare-only needs only the Python standard library.
This leaves bundled policy/configuration files untouched and writes generated
absolute-path metadata under ignored logs/replay/v35_selected/.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]


def prepare_runtime(root=ROOT):
    root = Path(root).resolve()
    bundle = root / 'artifacts/v35_selected'
    manifest = json.loads((bundle / 'manifest.json').read_text())
    for name, expected in manifest['files'].items():
        path = (bundle / name).resolve()
        if path.parent != bundle.resolve():
            raise ValueError('Invalid bundle file path')
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Selected bundle checksum differs: {name}')
    usd = (root / manifest['robot_model_usd']).resolve()
    usd.relative_to(root)
    if not usd.is_file():
        raise FileNotFoundError(usd)
    runtime = root / 'logs/replay/v35_selected'
    runtime.mkdir(parents=True, exist_ok=True)
    checkpoint = runtime / 'model_1250.pt'
    expected = manifest['files']['model_1250.pt']
    if not checkpoint.is_file() or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != expected:
        shutil.copy2(bundle / 'model_1250.pt', checkpoint)
    bank = json.loads((bundle / 'landing_states.json').read_text())
    bank['model_usd'] = str(usd)
    (runtime / 'landing_states.json').write_text(json.dumps(bank, indent=2))
    stance = json.loads((bundle / 'stance.json').read_text())
    stance['model'] = str(usd)
    (runtime / 'stance.json').write_text(json.dumps(stance, indent=2))
    config = json.loads((bundle / 'task_config.json').read_text())
    config['model_usd'] = str(usd)
    config['landing_states_file'] = str(runtime / 'landing_states.json')
    (runtime / 'task_config.json').write_text(json.dumps(config, indent=2))
    return dict(checkpoint=str(checkpoint), usd=str(usd),
                bank=str(runtime / 'landing_states.json'),
                stance=str(runtime / 'stance.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    args, remaining = parser.parse_known_args()
    paths = prepare_runtime()
    if args.prepare_only:
        print(json.dumps(paths, indent=2))
        return
    os.chdir(ROOT)
    argv = [sys.executable, str(ROOT / 'scripts/play_humanoid_6dof.py'),
            '--task', 'g1', '--checkpoint', paths['checkpoint'],
            '--usd_path', paths['usd'], '--landing_states_file', paths['bank'],
            '--stance_file', paths['stance'], *remaining]
    os.execv(sys.executable, argv)


if __name__ == '__main__':
    main()
