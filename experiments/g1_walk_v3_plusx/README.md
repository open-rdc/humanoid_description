# 前進方向を+Xへ訂正した歩行学習

ユーザー確認により、進む方向はモデル+X。「逆」という指定はモーターの角度方向の話で、前進方向の話ではなかった。
v1/v2は-Xを前進として学習していたため、その条件の結果として保持する。
この試行は報酬・観測・速度指令・実変位・交互前方着地の判定を+Xへ統一し、新規重みから学習する。

モデルの軸、角度原点、膝0〜70度、Hip roll -40〜約+57.3度、Hip pitch約±57.3度、質量、重心、慣性、モーター設定は変更していない。
確定保存版のURDF・USD・メッシュと、今回のコピーが同一であることを検証済み。
コピーのMODEL.jsonの前方ラベルだけ+Xへ訂正した。確定保存版そのものは変更していない。

報酬はv2のprogressプロファイルと同じ。静止時の速度追従0点、実前進、1cmの足上げ、交互前方着地を重視する。
目標速度0.2m/s、64環境、1500反復。初期姿勢・ネットワーク・PPO設定もv2と同じ。
静止できることは開始の条件にしない。旧学習の重みは使わない。

## 実行

```bash
/isaac-sim/python.sh scripts/train_humanoid_6dof.py --task g1 --g1_profile progress --forward_axis +X --headless --device cuda:0 --num_envs 64 --max_iterations 1500 --kit_args=--/renderer/multiGpu/enabled=false
```

進捗:

```bash
tail -f /tmp/humanoid_g1_walk_v3_plusx_training.log
```

保存先: `logs/rsl_rl/humanoid_6dof_g1_walk_v3_plusx/`。
再生時はチェックポイントに記録された前進方向を復元する。過去の-Xモデルを勝手に+Xへ読み替えない。
明示指定が保存済みの向きと違う場合は再生・再開を拒否する。

```bash
/isaac-sim/python.sh scripts/play_humanoid_6dof.py --task g1 --checkpoint <この試行のmodel.pt> --device cuda:0 --kit_args=--/renderer/multiGpu/enabled=false
```

方向を含むテスト54件が通過。+X移動が前進、-X移動が後退として評価され、観測の+X速度と正の指令も一致することを確認。
短い実環境チェック（1秒）で例外・リセットなし。学習した歩行の安定性を保証する試験ではない。
