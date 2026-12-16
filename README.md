# 微分可能 RRI

RRI-CUI 1.4.2.7 の計算を参照した JAX 実装です。RRI形式の入力を読み、対応する範囲で流出・水位・浸水深などを計算します。結果はJAX実装によるもので、すべての入力で原版と一致するものではありません。対応範囲と出力上の制限は[モデル](docs/model.md)と[出力形式](docs/output-formats.md)を参照してください。

原RRIモデルの著作権は土木研究所（ICHARM）にあります。計算結果を公表・頒布する場合は、原プログラムの著作権が土木研究所（ICHARM）にある旨と、改変プログラムによる結果である旨を明示してください。本プロジェクトの独自貢献部分は Apache-2.0 で許諾されており、原RRIに由来する権利関係にはRRIモデルプログラム利用許諾規約（営利利用時の事前申請など）が併せて適用されます。[ライセンス](LICENSE)・[NOTICE](NOTICE)・[利用条件](docs/distribution.md)

v0.2.0 の変更と検証範囲は[リリース概要](docs/release/v0.2-release-notes.md)を参照してください。

## 自分の `RRI_Input.txt` を実行する

Python 3.12 と [uv](https://docs.astral.sh/uv/) を用意し、このリポジトリを取得するかソースアーカイブを展開して、ルートで依存関係を準備します。

```bash
uv sync --locked
uv run rri run /path/to/my-case/RRI_Input.txt
```

入力を持っていない場合は、公式配布物に含まれる `RRI-CUI/Project/rectangle` をサンプルにできます。入力を作業用ディレクトリへコピーします。コピーするのは `RRI_Input.txt`、`location.txt`、`rain/`、`topo/` だけです。原版一式やGUIは不要です。

```bash
mkdir -p /path/to/my-case
cp /path/to/RRI-CUI/Project/rectangle/RRI_Input.txt \
  /path/to/RRI-CUI/Project/rectangle/location.txt /path/to/my-case/
cp -R /path/to/RRI-CUI/Project/rectangle/rain \
  /path/to/RRI-CUI/Project/rectangle/topo /path/to/my-case/
uv run rri run /path/to/my-case/RRI_Input.txt
```

入力ディレクトリから実行する場合は、ファイル名を省略して `uv run --project /path/to/jax-rri rri run` とできます。

出力先や出力形式は `RRI_Input.txt` の設定に従います。相対パスは入力ファイルのあるディレクトリを基準に解決します。既存のRRI出力は既定で上書きされます。保護するには `--no-overwrite` を指定してください。通常実行はRRIで指定した出力だけを作成し、checkpointやNPZの補助記録は作成しません。

この例の既定出力は `out/hs_*.out`、`out/hr_*.out`、`out/qr_*.out`（各10時刻）と `out/storage.dat` です。観測出力を有効にした入力では `hydro.txt` と `hydro_hr.txt` が `RRI_Input.txt` と同じディレクトリにできます。出力名、形式、列の説明は[出力形式](docs/output-formats.md)を参照してください。

対応していないモデル機能を有効にした入力は理由を示して拒否します。入力ファイルを編集せず、RRI設定の範囲で計算するための入口です。

## RRI出力を確認する

計算結果の格子を可視化するには、入力ファイルのあるディレクトリと、その入力が指定した格子出力のディレクトリを渡します。テキストの `hs_*.out` を読み込み、GIFやPNG画像を作成できます。

```bash
uv run python scripts/visualize_hs.py /path/to/my-case /path/to/my-case/out \
  --gif /path/to/surface.gif
```

## 検証・追試

公式RRI-CUIの原版ソースがあれば、公開コードが生成する合成流域で新しいJAX計算とFortran比較を追試できます。公式ケース入力を使う比較には、別途その入力が必要です。保存済み参照資産は不要です。固定合成流域、乱数入力の一括検証、一件の再現方法は[検証・追試手順](docs/reproduction.md)を参照してください。

検証手順と実行記録の扱いに関する設計は[再現性の設計方針](docs/design/reproducibility.md)を参照してください。

## 研究向けの利用

通常の `rri run` はRRI形式の計算を行う入口です。利用者が推定問題や最適化を組むための研究向けAPIは後続リリースで設計します。[研究APIの設計方針](docs/design/research-api-direction.md)

現在の `calibrate` / `replay` は固定した合成観測の検証実験であり、任意の研究課題に使う汎用パラメータ推定APIではありません。実装範囲と検証記録は[ドキュメント一覧](docs/README.md)を参照してください。
