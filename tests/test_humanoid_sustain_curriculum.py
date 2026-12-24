import unittest,sys,tempfile,json
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_sustain_curriculum import learn_sustain_curriculum
class CurriculumTests(unittest.TestCase):
 def test_stages_preserve_unique_global_iterations_and_horizons(self):
  calls=[];resets=[];raw=SimpleNamespace(step_dt=1/60,cfg=SimpleNamespace(episode_length_s=6.))
  env=SimpleNamespace(unwrapped=raw,reset=lambda:resets.append(raw.cfg.episode_length_s))
  runner=SimpleNamespace(current_learning_iteration=0)
  def learn(num_learning_iterations,init_at_random_ep_len):
   self.assertFalse(init_at_random_ep_len);start=runner.current_learning_iteration
   calls.append((start,start+num_learning_iterations-1,raw.cfg.episode_length_s));runner.current_learning_iteration+=num_learning_iterations-1
  runner.learn=learn
  with tempfile.TemporaryDirectory() as p:
   learn_sustain_curriculum(runner,env,p,{})
   meta=json.loads((Path(p)/'task_config.json').read_text());self.assertEqual(meta['episode_length_s'],20.)
  self.assertEqual(calls,[(0,499,8.),(500,999,12.),(1000,1499,20.)]);self.assertEqual(resets,[8.,12.,20.])
 def test_rejects_resumed_counter(self):
  with self.assertRaises(ValueError):learn_sustain_curriculum(SimpleNamespace(current_learning_iteration=20),None,None,{})
if __name__=='__main__':unittest.main()
