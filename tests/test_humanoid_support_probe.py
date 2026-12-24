import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_support_probe import support_qualified

class SupportProbeTests(unittest.TestCase):
 def row(self,side=0):
  x={'height_fail':False,'tilt_fail':False,'knee_fail':False,'height_m':.3,'tilt_deg':2.,'probe_root_vz_m_s':0.,'probe_angular_speed_rad_s':.1}
  for i in (0,1):
   x.update({f'foot/{i}/normal_force_z_n':90. if i==side else 10.,f'foot/{i}/contact':True,f'foot/{i}/slip_m_s':.01,f'foot/{i}/exact_sole_height_m':.001})
  return x
 def test_both_sides_can_qualify(self):
  for side in (0,1):self.assertTrue(support_qualified(self.row(side),side,100.))
 def test_fifty_fifty_or_low_total_load_is_not_support(self):
  for loads in ((50,50),(9,1),(75,25)):
   x=self.row();x['foot/0/normal_force_z_n'],x['foot/1/normal_force_z_n']=loads
   self.assertFalse(support_qualified(x,0,100.))
 def test_falling_sliding_or_high_swing_foot_is_not_success(self):
  for k,v in (('height_m',.27),('tilt_deg',25),('probe_root_vz_m_s',-.1),('probe_angular_speed_rad_s',1.),('foot/0/slip_m_s',.05),('foot/1/exact_sole_height_m',.01),('foot/0/contact',False),('knee_fail',True)):
   x=self.row();x[k]=v;self.assertFalse(support_qualified(x,0,100.))

if __name__=='__main__':unittest.main()
