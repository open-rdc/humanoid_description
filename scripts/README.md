# スクリプトの入口

通常の採用モデル再生は`play_selected_model.py`を使用します。Isaac SimのPython環境が必要です。

| 用途 | 入口・命名 |
|---|---|
| 採用モデルの再生 | `play_selected_model.py` |
| 共通の学習実装 | `train_humanoid_6dof.py` |
| 任意チェックポイントの再生 | `play_humanoid_6dof.py` |
| 版ごとの起動条件 | `../experiments/`の`train.sh` |
| 評価 | `evaluate_humanoid_*.py` |
| 集計 | `summarize_humanoid_*.py` |
| 診断・動作確認 | `diagnose_*`, `validate_*`, `preview_*` |
| 動画・画像の取得 | `record_*`, `capture_*` |
| USD/URDF構築 | `build_*`, `convert_*`, `prepare_*` |
| 制御・課題・報酬の実装 | `humanoid_*_task.py`など |

Pythonモジュール間のimportと過去の記録の参照を保つため、既存コードの配置は維持しています。過去の診断・記録用スクリプトにはローカルの絶対パスやログを必要とするものがあります。

以前このフォルダーにあった静止・足踏み・初期歩行の説明は`../docs/legacy/`へ移動しました。現在の採用モデルについてはルートのREADMEを優先してください。
