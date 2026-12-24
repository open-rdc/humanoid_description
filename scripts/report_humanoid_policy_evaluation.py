"""Render the measured policy evaluation; this script never changes simulation."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
out=root/'logs/diagnostics/g1_plusx_1499'
r=json.loads((out/'evaluation.json').read_text());s=r['summary'];a=json.loads((out/'analysis.json').read_text())
rows=r['samples'];first=s['episodes'][0];episode=rows[:first['end_sample']+1]
t=np.arange(1,len(episode)+1)/60
fig,axes=plt.subplots(2,3,figsize=(13,7))
def values(key):return np.array([row[key] for row in episode])
axes[0,0].plot(t,values('height_m'));axes[0,0].axhline(.2,color='red',ls='--');axes[0,0].set_title('Waist height / 0.20 m cutoff');axes[0,0].set_ylabel('m')
axes[0,1].plot(t,values('tilt_deg'));axes[0,1].axhline(60,color='red',ls='--');axes[0,1].set_title('Body tilt / 60 deg cutoff');axes[0,1].set_ylabel('deg')
axes[0,2].plot(t,values('forward_distance_m'),label='Root +X displacement');axes[0,2].plot(t,values('com_support_x_m'),label='COM ahead of support');axes[0,2].set_title('Forward motion and balance');axes[0,2].set_ylabel('m');axes[0,2].legend(fontsize=8)
for i,side,color in ((0,'Left','tab:blue'),(1,'Right','tab:orange')):
 prefix=f'foot/{i}/'
 axes[1,0].plot(t,values(prefix+'exact_sole_height_m')*1000,color=color,label=side+' mesh')
 axes[1,0].plot(t,values(prefix+'bbox_sole_height_m')*1000,color=color,ls='--',alpha=.7,label=side+' old bbox')
 mask=values(prefix+'contact').astype(bool)&values(prefix+'contact_point_valid').astype(bool)
 slip=values(prefix+'slip_m_s');slip[~mask]=np.nan
 axes[1,1].plot(t,slip,color=color,label=side)
 axes[1,2].step(t,values(prefix+'contact').astype(float)+i*2,where='post',color=color,label=side)
axes[1,0].axhline(10,color='gray',ls=':');axes[1,0].set_title('Actual vs old reward sole clearance');axes[1,0].set_ylabel('mm');axes[1,0].legend(fontsize=7)
axes[1,1].axhline(.02,color='red',ls=':');axes[1,1].set_title('Contact-point slip while grounded');axes[1,1].set_ylabel('m/s');axes[1,1].legend(fontsize=8)
axes[1,2].set_yticks([0,1,2,3],['L air','L contact','R air','R contact']);axes[1,2].set_title('Foot contact transitions')
for ax in axes.flat:ax.grid(alpha=.2);ax.set_xlabel('s')
fig.suptitle('Model 1499: first episode before automatic reset',fontsize=15)
fig.tight_layout();fig.savefig(out/'diagnosis.png',dpi=160);plt.close(fig)
left,right=s['feet']['0'],s['feet']['1']
text=f'''# ＋X歩行モデル1499の診断

対象: `{s['checkpoint']}`。探索ノイズなし、seed={s['seed']}、20秒の再生。
リセット前に測定。初期の歩容位相は各リセットでランダムに設定される。
これは同じモデル・平地での短い評価で、外乱に対する頑健性の試験ではない。

| 項目 | 結果 |
| --- | ---: |
| リセット | {s['falls']}回 |
| 膝・脚カバー接触 | {s['termination_counts']['knee_fail']}回 |
| 胴体高さ0.20m未満 | {s['termination_counts']['height_fail']}回 |
| 傾きによる終了 | {s['termination_counts']['tilt_fail']}回 |
| 10秒のエピソードを完走 | {s['full_episode_timeouts']}回 |
| 完了エピソードの平均継続時間 | {s['mean_completed_duration_s']:.3f}秒 |
| 継続時間の範囲 | {a['duration_range_s'][0]:.3f}〜{a['duration_range_s'][1]:.3f}秒 |
| 1エピソードの平均前進距離 | {s['mean_completed_forward_distance_m']:.3f}m |
| 実変位による平均前進速度 | {s['mean_forward_speed_m_s']:.3f}m/s |

## リセットの実体

接触で終わった9回はすべて右脚の `RP_Thigh_cover4`。
膝という判定名には、膝周辺の大腿・下腿カバーが含まれる。
最初の接触リセットでは胴体高さ{first['height_m']:.3f}m、傾き{first['tilt_deg']:.1f}度だった。
高さや傾きの限界に達する前に脚カバーが地面に当たるケースがある。
判定を緩めて解決することは今回行っていない。

## 足の滑りと踏み替え

接地中の接触点速度の平均は{s['mean_contact_slip_m_s']:.3f}m/s。
接触点データは左右とも接地中の100%で有効だった。
着地直後を除き、約50ms以上接地して10N以上の荷重がある条件でも平均{a['loaded_contact_slip_mean_m_s']:.3f}m/s。
その条件の中央値は{a['loaded_contact_slip_median_m_s']:.3f}m/s、2cm/sを超える割合は{a['loaded_contact_slip_gt_0_02_fraction']*100:.1f}%。
常に滑るのではなく、滑る場面が大きく平均を押し上げている。

左の接地率は{left['contact_fraction']*100:.1f}%、右は{right['contact_fraction']*100:.1f}%。
生の離地検出は左{left['liftoffs']}回、右{right['liftoffs']}回で、左右差と細かな接触切り替わりが大きい。
50ms以上の離地・足の前進2cm以上などを満たす交互前方着地は合計{s['valid_forward_landing_count']:.0f}回。
生の接触切り替わりを、そのまま有効な一歩として数えてはいない。

## 足裏高さの計算誤差

従来の報酬は足メッシュを囲む境界箱の8つの角で高さを計算していた。
メッシュに存在しない角が下側へ出るため、実際の足裏より低く見積もる。
今回の平均差は左{left['mean_bbox_height_underestimate_m']*1000:.1f}mm、右{right['mean_bbox_height_underestimate_m']*1000:.1f}mm。
1cmの足上げ目標と同程度の誤差。

同じ再生データで高さだけ実メッシュへ置き換えて再計算すると、足上げ報酬の平均レートは
{a['mean_clearance_reward_with_bbox']:.4f}から{a['mean_clearance_reward_with_actual_mesh']:.4f}へ変わる。
これはオフラインでの再採点であり、修正後に歩けるという証明ではない。
実際の遊脚高さの最大は左{left['max_swing_clearance_m']*1000:.1f}mm、右{right['max_swing_clearance_m']*1000:.1f}mmだった。

## 制御の状況

操作指令は全関節・全時刻の平均で{s['mean_action_clipping_fraction']*100:.1f}%が±1のクリップ端。
トルクが連続上限7.5Nmの95%以上に達する割合は{s['mean_torque_saturation_fraction']*100:.2f}%。
出力トルク不足を主因と断定できない。
モデルの膝上限は70度だが、今回の残差指令幅0.25radでは、実測の膝目標角は最大約26度。
モデルの物理角度制限と学習側の指令振幅は別の設定である。

## 修正方針

ユーザー指示により、足裏高さの計算をメッシュの凸包頂点へ変更する。
凸包の頂点集合から求める最低高さは、元メッシュ全頂点から求める最低高さと一致する。
荷重のある接地足の滑りが大きい場合は前進の正の加点を下げ、滑りの減点も調整する。
回転軸・関節原点・モデルの質量やモーター性能・接触終了条件は変更しない。
制御振幅は原因を混同しないよう、まず既存値を維持する。

![最初のエピソードの診断](diagnosis.png)

生データは `evaluation.json`、追加の集計は `analysis.json`。
評価コードの変更は計測専用で、元の学習済みモデルは変更していない。
'''
(out/'REPORT.md').write_text(text)
print(out/'REPORT.md')
