# 確定モデル：joint24軸、Hip roll下限-40度、膝0〜70度

ユーザー承認時点のモデルを独立したフォルダへ保存。今後の作業ファイルの変更はこの保存版に反映されない。

- 構成は最初のURDFから再構築。
- 膝はjoint24の位置を回転中心とし、元URDFのゼロ姿勢を0度とする。
- 左右Hip roll：-40〜約+57.3度。
- 左右Hip pitch：約-57.3〜+57.3度。
- 左右膝：0〜70度。制御する関節は合計6個。
- 質量・重心・慣性・回転軸・GIM8108-8の設定は直前の設定を維持。
- 総重量約9.282kg、waist_linkは2kg。連続トルク上限7.5Nm、速度上限320rpm、P=60 / D=0.2。

URDF、参照メッシュ、USDとその構成レイヤー、確認用スクリプト、設定・検証記録を同梱。
正確な値は [MODEL.json](MODEL.json)、保存ファイルのSHA256は `SHA256SUMS`。
GUIは姿勢と可動範囲の確認用。このモデルでの学習はまだ行っていない。
学習スクリプトの既定モデルを自動的に切り替える変更はしていない。

## 保存版を表示

```bash
cd /workspace/isaaclab/data_storage/humanoid_description/models/humanoid_joint24_roll_m40_knee70_20261119
env -u XAUTHORITY DISPLAY=:1 /isaac-sim/python.sh scripts/preview_humanoid_motors.py --motor_group hip_roll --device cuda:0 --kit_args='--/renderer/multiGpu/enabled=false --/app/settings/loadUserConfig=false'
```

USDを開く場合は `usd/from_original_joint24/humanoid_joint24_original.usd`。
今後の編集では保存版を上書きせず、作業用コピーを作ること。

検証結果は `VALIDATION.json`。USDの構成レイヤーはすべてこの保存フォルダ内で解決できることを確認済み。材質のOmniPBRはIsaac Sim標準のMDLを使用する。
