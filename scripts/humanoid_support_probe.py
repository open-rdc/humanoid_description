"""Conservative near-ground unilateral-load proof for diagnostic trajectories."""
def support_qualified(row,side,weight):
 total=sum(row[f'foot/{j}/normal_force_z_n'] for j in (0,1))
 load=row[f'foot/{side}/normal_force_z_n'];other=row[f'foot/{1-side}/normal_force_z_n']
 return bool(not any(row[k] for k in ('height_fail','tilt_fail','knee_fail'))
  and row['height_m']>=.28 and row['tilt_deg']<20
  and abs(row['probe_root_vz_m_s'])<.05 and row['probe_angular_speed_rad_s']<.75
  and row[f'foot/{side}/contact'] and row[f'foot/{side}/slip_m_s']<=.03
  and row[f'foot/{1-side}/exact_sole_height_m']<=.003
  and total>=.8*weight and load/max(1,total)>=.85 and load>=.75*weight and other<=.15*weight)
