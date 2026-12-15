# ドキュメント

- [通常実行](../README.md)と[出力形式](output-formats.md)
- [新しいJAX・Fortran比較](reproduction.md)
- [モデルと検証](model.md)
- [利用条件](distribution.md)
- [v0.2 リリースノート](release/v0.2-release-notes.md)
- [v0.1 リリースノート](release/v0.1-release-notes.md)
- [研究APIの設計方針](design/research-api-direction.md)

## 開発者向けテスト

Python 3.12 と [uv](https://docs.astral.sh/uv/) を用意し、リポジトリのルートで次を実行します。

```sh
uv sync --locked
uv run --locked pytest
```

pytest は外部データ、`RRI_DATA_ROOT`、原版、Docker を使いません。河道付き合成流域では通常実行・微分用経路・検証用実行の順計算をJAX内で照合し、チェックポイント再開、水収支、出力精度も確認します。勾配自体の照合や原版 Fortranとの独立比較は含まず、後者は[合成河道付き小流域の追試](reproduction.md#合成河道付き小流域を原版と比較する)で行います。
