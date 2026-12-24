# 遊脚の接地残りを抑え、接地・荷重を観測する試行

前回v8の4秒評価で右足接地93%、右最大足上げ3.1mm、左接地29%。右足引きずりが残り、3回とも膝周辺接触で終了。測定は `logs/diagnostics/g1_v8_exchange/evaluation.json`。

- v8の荷重移動・有効交互着地・着地後荷重保持を維持。
- 周期0.8秒の各脚の遊脚区間で、開始・終了に余裕を持たせた中間部分について8mm未満の足裏高さにペナルティ（係数2）。両足接地のままでは回避できない。
- 支持予定区間に足が接地していない場合のペナルティ（係数1）。両足ジャンプで遊脚の罰を回避させない。
- 方策観測へ左右の接地2値と法線荷重2値（100Nで正規化、0〜2）を追加。観測32→36。接触・荷重は既存のシミュレーション接触センサーから得る。
- 旧チェックポイントは旧観測次元で再生可能。新しい方策は別モデルとして最初から学習する。

モデル、膝−10〜70度、モーター、制御ゲイン・行動振幅、初期姿勢、転倒条件は同じ。91テスト成功。64環境・最低1500更新。

```bash
/isaac-sim/python.sh scripts/train_humanoid_6dof.py --task g1 --g1_profile phase --forward_axis +X --headless --device cuda:0 --num_envs 64 --max_iterations 1500 --kit_args=--/renderer/multiGpu/enabled=false
```

ログ: `/tmp/humanoid_g1_walk_v9_phase_training.log`
