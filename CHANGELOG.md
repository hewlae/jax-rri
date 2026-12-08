# 変更履歴

## [0.1.0]

- 初回公開リリース（RRI-CUI 1.4.2.7 の対応範囲を参照した微分可能 JAX 実装）。
- `rri run [RRI_Input.txt]` による RRI 形式の通常計算・出力（`--no-overwrite` 対応）と、`scripts/visualize_hs.py` による格子出力の GIF / PNG 可視化を提供。
- 外部データルート（`RRI_DATA_ROOT`）を用いた検証・Fortran 比較用の `rri-verify` CLI と、Intel Fortran 実行用の Docker 補助スクリプト（`scripts/ifx`）を同梱。
