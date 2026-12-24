# 足裏計算・接地中の滑りを修正した +X 歩行学習

前の評価: `logs/diagnostics/g1_plusx_1499/REPORT.md`。20秒で15回リセット（膝周辺カバー接触9回、高さ不足6回）。継続荷重接触でも滑りが断続的に発生。

## 修正

- 足裏高さを局所AABBの架空の角から計算していた誤差を修正。衝突メッシュの凸包頂点から世界座標の最低高さを計算する。実メッシュとの支持高さを102方向で起動時検証。
- 法線荷重で重み付けした接触点の水平速度を滑り速度とする。接触点速度はリンク並進速度と角速度の寄与を含む。
- 正の速度追従・前進報酬に `exp(-(slip/0.05)^2) * clip(total_normal_force/10,0,1)` を掛ける。負の報酬は維持する。
- 滑りペナルティ係数を0.2から2.0へ変更。遊脚の速度は荷重ゼロなので含まない。
- 足上げ報酬には荷重ゲートのみ適用。滑りによる追加ゲートは掛けない。

形状、質量、重心、軸、関節制限、DCモーター、PDゲイン、action scale、初期姿勢、終了条件はv3から変更していない。学習モデルの再開ではなく新規学習。改善した歩行が獲得できるかは学習後に別途評価する。

## 検証

67件の単体テスト成功。実モデル1環境・60ステップのゼロ行動確認完了（静止できることを学習開始条件にはしない）。結果は `diagnostics/`。

## 学習

```bash
/isaac-sim/python.sh scripts/train_humanoid_6dof.py --task g1 --g1_profile contact --forward_axis +X --headless --device cuda:0 --num_envs 64 --max_iterations 1500 --kit_args=--/renderer/multiGpu/enabled=false
```

ログ: `/tmp/humanoid_g1_walk_v4_contact_training.log`
