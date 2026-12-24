"""Check relocation and integrity of the selected replay bundle without Isaac Sim."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('selected_replay', Path(__file__).resolve().parents[1] / 'scripts/play_selected_model.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class SelectedBundleTests(unittest.TestCase):
    def make_bundle(self, root):
        root = Path(root)
        bundle = root / 'artifacts/v35_selected'
        bundle.mkdir(parents=True)
        model = root / 'models/approved/robot.usda'
        model.parent.mkdir(parents=True)
        model.write_text('#usda 1.0\n')
        (bundle / 'model_1250.pt').write_bytes(b'fixture-policy-bytes')
        for name, value in [('task_config.json', {'model_usd': '/old/robot.usda', 'landing_states_file': '/old/bank.json', 'pd_gains': {'stiffness': 60, 'damping': .2}}), ('landing_states.json', {'model_usd': '/old/robot.usda', 'states': [{'joint_pos': [.1] * 6}]}), ('stance.json', {'model': '/old/robot.usda', 'joint_positions': {'knee': .2}})]:
            (bundle / name).write_text(json.dumps(value))
        files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in bundle.iterdir()}
        (bundle / 'manifest.json').write_text(json.dumps({'robot_model_usd': 'models/approved/robot.usda', 'files': files}))
        return bundle, model

    def test_relocation_keeps_control_values_and_bundle_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            bundle, model = self.make_bundle(folder)
            before = {p.name: p.read_bytes() for p in bundle.iterdir()}
            paths = module.prepare_runtime(folder)
            config = json.loads((Path(paths['checkpoint']).parent / 'task_config.json').read_text())
            bank = json.loads(Path(paths['bank']).read_text())
            self.assertEqual(config['model_usd'], str(model))
            self.assertEqual(bank['model_usd'], str(model))
            self.assertEqual(config['pd_gains'], {'stiffness': 60, 'damping': .2})
            self.assertEqual(Path(paths['checkpoint']).read_bytes(), b'fixture-policy-bytes')
            self.assertEqual(before, {p.name: p.read_bytes() for p in bundle.iterdir()})

    def test_tampered_policy_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            bundle, _ = self.make_bundle(folder)
            (bundle / 'model_1250.pt').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                module.prepare_runtime(folder)


if __name__ == '__main__':
    unittest.main()
