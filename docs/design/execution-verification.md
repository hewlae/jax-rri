# 通常実行と検証の責務

通常のRRI計算、研究用の区間計算、外部資産を使う再現検証、開発時の記録確認を別の入口に分ける。数値核は共有しても、入力資産、出力の種類、実行記録の責務を混同しない。

## 通常のRRI実行

`rri run [RRI_Input.txt]` は利用者の入力を読み、入力で指定されたRRI形式の出力だけを作る。原版、`RRI_DATA_ROOT`、登録ケース、検証用Fortran結果には依存しない。既存出力は既定で置き換え、`--no-overwrite` で保護できる。通常実行はNPZ、checkpoint、実行ソースのコピー、補助run記録を生成しない。

## 研究用の区間計算

[`rri.research`](../research.md) は Python から入力を準備し、指定した区間の観測点系列と次の計算に必要な状態をメモリ上で返す。観測の選び方、目的関数、最適化、結果の保存は呼び出し側が決める。[研究用 API の設計方針](research-api-direction.md)

## 検証・追試

`rri-verify` と `python -m rri.verification` は `prepare`、`fortran`、`jax`、`compare`、`check`、`sweep`、`local`、`sensitivity`、`calibrate`、`replay` を提供する検証入口である。ケース入力、原版、Fortran基準結果や保存済み参照は外部の `RRI_DATA_ROOT` に置く。`./scripts/ifx` はIntel環境を用意するDocker helperとして継続する。

検証用JAX実行では、比較・再開と実行追跡に必要なNPZ系列、snapshot、checkpoint、入力と環境のmetadata、実行ソースを保持する。これらは通常のRRI出力ではなく、検証runの成果物である。

第三者は公式配布物と必要なケースデータを各自の外部データルートに置き、新しいJAX計算とFortran比較を行える。`local` は実行先に生成した原版の複製に記録処理を追加し、局所比較の参照値を新しく生成する。[再現性の設計方針](reproducibility.md)を参照。

`sensitivity` は完了した `local basin` の記録を使う独立した L2 診断である。原版同士のコンパイラ条件比較と ±1 ULP の感度を記録する。診断の完了状態は既存の17項目の合否を変更しない。[感度診断](../verification/sensitivity.md)

`calibrate` / `replay` は合成観測を用いる固定された検証実験である。[研究用 API の検証](../verification/research.md)とは対象とする呼び出し経路が異なる。

## 検証コードの配置

[検証階層と目的](../verification/README.md)は判定ごとに整理する。例えば同じ河道の試験でも、各段で体積を与え直す判定と試行全体の判定は別の階層に属する。コードは共通の入力や記録処理を共有できるよう、処理の役割で分ける。

| `rri/verification/` 以下 | 役割 |
| --- | --- |
| `cases/` | 公式入力とその派生条件の準備、合成流域と乱数入力の生成 |
| `reference/` | 原版のビルドと実行、同梱参照値の記録形式 |
| `comparison/` | 出力の読み取り、指標の計算、流域比較の合否基準 |
| `simulation/` | JAX の実行と記録、流域の出力比較、複数ケースの一括実行 |
| `local/` | 個別の物理過程や積分の途中状態を調べる試験と、その試験固有の記録・判定 |
| `checks/` | 水収支、刻みの細分化、再開、勾配、校正などの検査 |

`tests/physics/` は数値計算と参照値の照合、`tests/execution/` は計算経路と入出力、`tests/verification/` は検査処理そのものを主に対象とする。例えば「参照値が欠けていれば失敗する」ことの確認は、原版との数値一致の根拠には含めない。
