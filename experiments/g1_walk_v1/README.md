# G1を参考にした新規歩行学習

目的は物理的な前方（モデル-X）へ0.3m/sで歩くこと。静止できることは前提にしない。
以前の足踏み・立位・前方着地・膝曲げ誘導の報酬、および以前の学習済み重みは使わない。
確定したモデルの作業用コピーを `model/` に置き、確定保存版は編集していない。

## 参照

Unitree公式 `unitree_rl_lab` のG1 29自由度速度学習設定を参考にした。
参照コミットは `4960b84732b0c2ec593dccbfe963fda1bcd7b1e3`。
固定したURLと参照ファイルのSHA256は [reference.json](reference.json)。

- [G1の報酬・制御設定](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py)
- [報酬の実装](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/mdp/rewards.py)
- [PPO設定](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/agents/rsl_rl_ppo_cfg.py)

G1の学習スタック全体を移植したものではない。6自由度の固定モデル向けに独立したテンソル実装を作成した。

## 報酬

下表は単位時間当たりの係数。実際の報酬は制御周期dtを掛けて積分する。

| 加点 | 係数 |
| --- | ---: |
| 平面速度追従（std=0.5m/s） | 1.0 |
| ヨー角速度追従（目標0） | 0.5 |
| 生存 | 0.15 |
| 左右の位相と実接地の一致 | 0.5 |
| 遊脚の足裏クリアランス | 1.0 |

| 減点 | 係数 |
| --- | ---: |
| 上下速度² | 2.0 |
| ロール・ピッチ角速度² | 0.05 |
| 関節速度² | 0.001 |
| 関節加速度² | 2.5e-7 |
| 操作変化² | 0.05 |
| 関節のソフト制限超過 | 5.0 |
| 関節の機械的仕事率 | 2e-5 |
| 股関節ロールの基準姿勢からのずれ | 1.0 |
| 胴体の傾き | 5.0 |
| 胴体高さのずれ² | 10.0 |
| 接地中の足滑り | 0.2 |
| 足以外の接触 | 1.0 |

歩容周期0.8秒、左右の位相差0.5周期、接地割合0.55を参考設定から採用。
足上げ目標はG1の10cmをそのまま使わず、実足裏の2.5cmに変更。
足上げ報酬は予定された遊脚が非接地で、反対脚が接地している場合だけ与える。
静止時に足上げ報酬が得られることを防ぐため、実際の足裏高さにもゲートを設ける。

## 制御・モデル・初期姿勢

- 膝0〜70度、Hip roll -40〜約+57.3度、Hip pitch約±57.3度を維持。
- 質量・重心・慣性・軸方向、DCモーター7.5Nm上限、320rpm上限、PD 60/0.2を維持。
- G1の位置指令振幅0.25radを参考に、6関節とも0.25radに設定。
- 物理480Hz、制御60Hz。指令のフィルタと速度制限を維持。
- 足裏接地と重心位置に合わせ、膝約11度の初期姿勢を新たに計算。詳細は [stance.json](stance.json)。関節の0度定義は変更していない。
- 無操作で立ち続けることは学習開始の条件にしていない。4秒のゼロ操作テストでは約1.38秒で姿勢が崩れて膝接触リセット。接地センサー・関節制限・報酬計算は動作した。

## 観測・学習

G1を参考にスケールした角速度・重力・関節角・関節速度・前回操作と、速度・速度指令・位相を含む32観測。
G1の履歴5フレーム・privileged criticは今回移植していない。摩擦や質量のランダム化、外力プッシュも今回適用していない。
PPOは参照設定と同じ512/256/128、rollout24、初期ノイズ1.0、学習率1e-3（adaptive）、entropy0.01、epochs5、minibatches4。
まず64環境・1500反復で試行。旧チェックポイントからの再開ではない。

## 実行と確認

```bash
/isaac-sim/python.sh scripts/train_humanoid_6dof.py --task g1 --headless --device cuda:0 --num_envs 64 --max_iterations 1500 --kit_args=--/renderer/multiGpu/enabled=false
tail -f /tmp/humanoid_g1_walk_training.log
```

保存先は `logs/rsl_rl/humanoid_6dof_g1_walk_v1/`。
再生は `scripts/play_humanoid_6dof.py --task g1 --checkpoint <保存モデル>`。
報酬の実装は `scripts/humanoid_g1_rewards.py`。
テスト43件を通過。診断記録は `diagnostics/`。

## 前進方向の訂正

この試行は-Xを前進と解釈していた旧試行。ユーザー確認済みの正しい前方は+X。以後は `experiments/g1_walk_v3_plusx/` を参照。旧条件を再現する場合だけ `--forward_axis=-X` を明示する。旧結果のファイルと重みは変更していない。
