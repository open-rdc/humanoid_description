# 足上げ過多と着地後の不安定性を改善する試行

前回の診断は `logs/diagnostics/g1_v6_knee_m10/REPORT.md` と `evaluation.json`。左右とも足上げは出るが最大約14cm、約1秒でリセット。足上げ量を増やし続ける方策より、着地と荷重保持を優先する。

## 変更

- 足上げ報酬係数4→1.5、前方振り出し2→1。1cmまで滑らかに増え、3cm超では報酬を減衰。3cmを超える上げすぎにペナルティ（0.5、3cmで正規化、二乗上限9）。
- 横速度二乗ペナルティ係数3を追加。胴体ロール・ピッチ角速度係数0.05→0.10。
- 条件を満たす前進交互着地を一回0.3→0.5。
- その着地後、該当足が20N以上を支え、足の滑り0.05m/s以下、胴体傾き20度以内、高さ正常を100ms連続で保てた場合、一回0.25。接地・荷重・姿勢を失うと候補を破棄し、リセットで状態を消す。単なる静止や接触チャタリングでは獲得しない。
- 診断の着地数を報酬係数で正しく割るよう修正。

形状・軸・質量・重心・膝−10〜70度・モーター・PD・行動の大きさ・初期姿勢・転倒条件は維持。79テスト成功。旧モデルから再開せず新規学習、64環境・最低1500更新。再生と継続時間で学習結果を判断する。

```bash
/isaac-sim/python.sh scripts/train_humanoid_6dof.py --task g1 --g1_profile balance --forward_axis +X --headless --device cuda:0 --num_envs 64 --max_iterations 1500 --kit_args=--/renderer/multiGpu/enabled=false
```

ログ: `/tmp/humanoid_g1_walk_v7_balance_training.log`
