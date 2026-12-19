# 通常実行と検証の責務

通常のRRI計算、外部資産を使う再現検証、開発時の記録確認を別の入口に分ける。数値核は共有しても、入力資産、出力の種類、実行記録の責務を混同しない。

## 通常のRRI実行

`rri run [RRI_Input.txt]` は利用者の入力を読み、入力で指定されたRRI形式の出力だけを作る。原版、`RRI_DATA_ROOT`、登録ケース、検証用Fortran結果には依存しない。既存出力は既定で置き換え、`--no-overwrite` で保護できる。通常実行はNPZ、checkpoint、実行ソースのコピー、補助run記録を生成しない。

## 検証・追試

`rri-verify` と `python -m rri.verification` は `prepare`、`fortran`、`jax`、`compare`、`check`、`sweep`、`local`、`calibrate`、`replay` を提供する検証入口である。ケース入力、原版、Fortran基準結果や保存済み参照は外部の `RRI_DATA_ROOT` に置く。`./scripts/ifx` はIntel環境を用意するDocker helperとして継続する。

検証用JAX実行では、比較・再開と実行追跡に必要なNPZ系列、snapshot、checkpoint、入力と環境のmetadata、実行ソースを保持する。これらは通常のRRI出力ではなく、検証runの成果物である。

第三者は公式配布物と必要なケースデータを各自の外部データルートに置き、新しいJAX計算とFortran比較を行える。`local` は実行先に生成した原版の複製に記録処理を追加し、局所比較の参照値を新しく生成する。[再現性の設計方針](reproducibility.md)を参照。

`calibrate` / `replay` は合成観測を用いる固定された検証実験であり、汎用的な研究APIではない。研究者が任意の推定問題を組むAPIは後続リリースで扱う。[研究APIの設計方針](research-api-direction.md)
