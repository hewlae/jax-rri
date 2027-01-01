# 微分可能 RRI

降雨流出氾濫モデル RRI（Rainfall-Runoff-Inundation）の JAX 実装です。土木研究所（ICHARM）の Fortran 版 RRI-CUI 1.4.2.7 を比較の基準としています。RRI形式の入力を読み、対応する範囲で流出・水位・浸水深などを計算します。結果はJAX実装によるもので、すべての入力で原版と一致するものではありません。対応範囲と出力上の制限は[モデル](docs/model.md)と[出力形式](docs/output-formats.md)を参照してください。

原RRIモデルの著作権は土木研究所（ICHARM）にあります。計算結果を公表・頒布する場合は、原プログラムの著作権が土木研究所（ICHARM）にある旨と、改変プログラムによる結果である旨を明示してください。本プロジェクトの独自貢献部分は Apache-2.0 で許諾されており、原RRIに由来する権利関係にはRRIモデルプログラム利用許諾規約（営利利用時の事前申請など）が併せて適用されます。[ライセンス](LICENSE)・[NOTICE](NOTICE)・[利用条件](docs/distribution.md)

[通常実行](#自分の-rri_inputtxt-を実行する) · [研究用 Python API](docs/research.md) · [原版との比較](docs/verification/README.md) · [文書一覧](docs/README.md)

[v0.4.0](docs/release/v0.4-release-notes.md) で研究用 API の試験提供を始めました。入力ファイルをお持ちでない方も[合成流域での計算](docs/research.md)を試せます。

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

地下水や蒸発散など、[未対応のモデル機能](docs/model.md#対応する物理過程)のスイッチが有効な入力は拒否します。河道の流向が `-1` の場合、連携用の `ro_*.out` は出力されません。

## RRI出力を確認する

計算結果の格子を可視化するには、入力ファイルのあるディレクトリと、その入力が指定した格子出力のディレクトリを渡します。テキストの `hs_*.out` を読み込み、GIFやPNG画像を作成できます。

```bash
uv run python scripts/visualize_hs.py /path/to/my-case /path/to/my-case/out \
  --gif /path/to/surface.gif
```

## 原版 RRI との比較・追試

**原版との一致を確認した範囲は、計算条件と出力量によって異なります。** v0.3.0 の検証対象（`54e1b9b`）では公式 `rectangle` と合成流域108件が全判定に合格しました。ソロ川の360時間計算では、両格子で内部河道水深が基準内に収まり、内部河道流量は基準を超えました。`solo30s` では最大浸水深の最大絶対差と地点の流量・水深の RMSE も基準を超えました。

[原版の再現性について確認できたこと](docs/verification/README.md#原版の再現性について確認できたこと)に局所試験と流域計算の関係を、[版別の実行結果](docs/verification/README.md#版別の実行結果)に各指標の値と限界を示します。対応機能や入力条件は[モデル仕様](docs/model.md)を参照してください。

[河道](docs/verification/river.md)、[斜面流・浸透](docs/verification/surface.md)、[適応刻み](docs/verification/rk.md)の局所比較は、同梱の Fortran 参照値を使って原版や Docker なしで試せます。参照値には記録処理を加えた改変版 RRI-CUI 1.4.2.7 の計算結果が含まれます。

```bash
uv run --locked pytest tests/physics/test_fortran_reference.py
```

原版から参照値を再生成する場合は、各自で入手した RRI-CUI のソースと Makefile を使います。合成流域の入力は自動生成でき、公式ケースの入力は別途用意します。[検証・追試手順](docs/reproduction.md)

## 研究向けの利用

`rri.research` の `model.run(state, inputs, steps=k)` で指定した区間の流量・河道水深と終端状態を取り出せます。同じ助走状態から複数の粗度を試したり、自作の損失を JAX で微分したりできます。

Python 3.12 と [uv](https://docs.astral.sh/uv/) を用意し、ソースのルートで実行します。Python 起動時に CPU と倍精度を指定します。

```sh
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --locked python examples/research_window.py
```

[クイックスタート](docs/research.md) · [自分の流域で使う](docs/research/how-to.md) · [API リファレンス](docs/research/reference.md) · [研究用 API の検証範囲](docs/verification/research.md)

原版との順計算の一致だけでは、勾配の精度や推定の成否は分かりません。微分の検査方法と限界は[微分の検証範囲と読み方](docs/verification/gradients.md)を参照してください。
