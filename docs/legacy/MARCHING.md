# その場足踏み（march）

前進速度指令なしで、開始位置を保ちながら足を交互に上げる独立タスク。
補正済みUSD・初期姿勢・膝の伸展〜90度制限・GIM8108-8の性能を使用。
歩行モデルは48観測、marchはCOMと位置ずれを含む52観測のため重みを直接引き継がない。

- 周期1.0秒、左右の位相差0.5周期、接地割合0.60。
- 遊脚中盤の目標足裏クリアランス2.5cm、着地時は0cm。
- 足の衝突形状のローカル境界箱を現在の姿勢へ変換して足裏高さを計算。
- 反対脚が実際に接地している場合だけ、予定された遊脚の高さ追従に報酬。
- 静止した両足接地では足上げ報酬なし。両足を浮かせる跳躍にも報酬なし。
- 位置ずれ・開始時の足位置からの水平ずれ・足滑り・胴体姿勢を評価。
- 立位専用の「常に両足接地」報酬と「足を上げる」ペナルティは除去。
- 開始位置から20cmを超えるとリセット。転倒・膝接触判定も維持。

学習:

```bash
/isaac-sim/python.sh scripts/train_humanoid_6dof.py --task march --num_envs 32 --max_iterations 1500 --device cuda:0 --kit_args=--/renderer/multiGpu/enabled=false
```

画面なしなら `--headless` を追加する。進捗は `/tmp/humanoid_march_training.log`。
保存先は `logs/rsl_rl/humanoid_6dof_march_v1/`。
再生は `scripts/play_humanoid_6dof.py --task march --checkpoint <model.pt>`。

追加報酬は `humanoid_march_rewards.py`、振る舞いの検証は `tests/test_humanoid_march.py`。

## 股関節を大きく動かす試行

`--hip_pitch_action_scale 0.50` で左右の `left_leg_joint2` / `right_leg_joint2` の初期姿勢からの指令振幅だけを±0.30radから±0.50radへ変更できる。膝、股関節ロール、物理角度制限、PDゲイン、モータートルク、目標角速度制限は変更しない。
現在の試行は `model_50.pt` から再開し、保存先を `logs/rsl_rl/humanoid_6dof_march_hip50/`、ログを `/tmp/humanoid_march_hip50_training.log` としている。
再生で `--checkpoint` を明示すると、その実行の `task_config.json` から学習時のaction_scaleを復元する。
