# 前進・踏み替えを重視する歩行試行（progress）

確定モデルは変更せず、以前のG1参考試行とは別の新規学習。
初期目標速度は物理的な前方（モデル-X）へ0.2m/s。静止できることは開始条件にしない。
まずこの速度で踏み替えが出るかを確認し、その後の試行で0.3m/sへの引き上げを判断する。自動昇格は今回入れていない。

## 変更点

- 速度追従は静止時の基準値を差し引き、静止0・目標速度1。sigma=0.15m/s、係数3.0。
- 実際の胴体変位から計算する前進量に係数1.5で加点。後退は減点。
- 正の前進・速度追従点は、35度以内の傾き・基準高さから6cm以内・接地あり・転倒していない場合だけ有効。
- 両足接地でも得点できた接地位相一致の加点を除去。
- 足上げは1cmを目標とし、ミリ単位から連続的に加点。予定された遊脚と反対側の接地が条件。自身の接地状態によるオン・オフは使わない。
- 交互の前方着地は1回につき+0.1。50ms以上の離地、足の前進2cm以上、胴体前進5mm以上、反対足より5mm以上前での着地、反対脚の接地が条件。
- 生存の係数0.15→0.05、股関節ロールの姿勢偏差ペナルティ1.0→0.2。
- その他の姿勢、足滑り、角度限界、消費仕事、操作変化の減点はG1参考試行のものを維持。

連続報酬はdtで積分し、着地イベントは1回分をそのまま加算する。
モデルの膝0〜70度、Hip roll下限-40度、軸方向、質量、重心、慣性、モーター性能は維持。
初期姿勢・観測32次元・ネットワーク・PPO設定・操作振幅は前回と同じにし、報酬と速度指令を主な比較対象にした。
旧学習モデルの重みは使わない。

## 実行

```bash
/isaac-sim/python.sh scripts/train_humanoid_6dof.py --task g1 --g1_profile progress --headless --device cuda:0 --num_envs 64 --max_iterations 1500 --kit_args=--/renderer/multiGpu/enabled=false
```

進捗:

```bash
tail -f /tmp/humanoid_g1_walk_v2_training.log
```

保存先: `logs/rsl_rl/humanoid_6dof_g1_walk_v2/`。
旧試行は `humanoid_6dof_g1_walk_v1/` に残る。

再生:

```bash
/isaac-sim/python.sh scripts/play_humanoid_6dof.py --task g1 --checkpoint <この試行のmodel.pt> --device cuda:0 --kit_args=--/renderer/multiGpu/enabled=false
```

再生時のプロファイルはチェックポイント横の `task_config.json` から復元する。
G1の参照版は [reference.json](reference.json)。今回の追加報酬は `scripts/humanoid_g1_progress_rewards.py`。

49件のテストが通過。静止・後退・跳躍・接触のちらつき・着地条件を検証。
実環境の短い動作確認（1秒）では例外とリセットはなし。長時間の安定性や歩行の獲得を保証する試験ではない。

## 前進方向の訂正

この試行は-Xを前進と解釈していた旧試行。ユーザー確認済みの正しい前方は+X。以後は `experiments/g1_walk_v3_plusx/` を参照。旧条件を再現する場合だけ `--forward_axis=-X` を明示する。旧結果のファイルと重みは変更していない。
