# ドキュメント

| 調べたいこと | 読む文書 |
| --- | --- |
| 自分の入力で流出計算を行う | [通常実行](../README.md)・[出力形式](output-formats.md) |
| 対応する物理過程、入力、単位、積分方法を知る | [モデル仕様](model.md) |
| どこまで原版と一致したか、何が未確認かを知る | [計算範囲・検証目的と版別の結果](verification/README.md)・[比較指標と判定基準](verification/criteria.md) |
| どの量を何で微分し、何と比較したかを知る | [微分の検証範囲と読み方](verification/gradients.md) |
| 勾配を使った推定と予測の結果を知る | [合成観測による粗度推定](verification/README.md#合成観測による粗度推定) |
| 原版との比較や JAX の検査を自分で実行する | [検証・追試手順](reproduction.md)・[入出力の検査](verification/native-io.md) |
| 利用・配布条件を確認する | [利用条件](distribution.md) |
| 各版の公開時点の結果を確認する | [v0.3](release/v0.3-release-notes.md)・[v0.2](release/v0.2-release-notes.md)・[v0.1](release/v0.1-release-notes.md) |

## 設計方針

- [再現性の目標と差異の調べ方](design/reproducibility.md)
- [通常実行と検証の責務](design/execution-verification.md)
- [研究向け API](design/research-api-direction.md)

## 開発者向けテスト

Python 3.12 と [uv](https://docs.astral.sh/uv/) を用意し、リポジトリのルートで次を実行します。

```sh
uv sync --locked
uv run --locked pytest
```

pytest は外部データ、`RRI_DATA_ROOT`、原版、Docker を使いません。河道3セルの345状態、斜面流・浸透の29条件、適応刻みの境界については、同梱の Fortran 参照値と JAX の計算結果を照合します。[計算範囲・検証目的と版別の結果](verification/README.md)で、pytest が調べる項目と別途原版を実行する項目を確認できます。
