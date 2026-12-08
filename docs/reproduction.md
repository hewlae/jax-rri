# 検証・追試

この文書は、RRI利用者向けの通常実行ではなく、登録ケースを準備し、JAX計算とFortran参照を比較する手順です。自分の `RRI_Input.txt` を実行するだけなら `RRI_DATA_ROOT` や原版ファイルは不要です。[通常実行](../README.md#自分の-rri_inputtxt-を実行する)を参照してください。

## できることと必要な資産

公開されたコードと公式配布物を使い、登録ケースの新しいJAX計算、必要に応じてFortran計算、両者の比較を行えます。原版、入力データ、ビルド、計算結果はリポジトリ外の `RRI_DATA_ROOT` に置きます。公式データの利用条件は個別に確認し、データをリポジトリへ追加しないでください。

公式配布物の `rectangle` 入力とRRI-CUI原版があれば、新しいJAX/Fortran比較を実施できます。比較では同じ入力でFortranを新たに計算し、その出力を参照として使うため、過去に保存した比較資産は必要ありません。なお、開発時の保存済み参照資産や計装スクリプトを使う17項目の固定回帰は公開配布物には含まれません。

Python 3.12、uvが必要です。Fortran参照を新たに計算する場合は、起動中のDocker（MacではDocker Desktop）が必要です。実行前に `docker version` を実行し、ClientとServerの両方が表示されることを確認してください。Apple Siliconでもコンテナは `linux/amd64` を使います。マウントに失敗した場合は、Docker Desktopのファイル共有設定で `RRI_DATA_ROOT` と、別途設定した場合は `RRI_UPSTREAM_ROOT` の場所を共有対象にしてください。Windowsは未検証です。wheel単独導入はサポート対象外のため、ソースチェックアウトから利用します。

## 外部データルートを準備する

書き込み可能なディレクトリを作成し、その絶対パスを設定します。相対パス、存在しないパス、シンボリックリンクは受け付けません。自動で別の場所へ切り替えることもありません。

```bash
mkdir -p /path/to/rri-data
export RRI_DATA_ROOT=/path/to/rri-data
uv sync --locked
```

データルートの基本構成は次のとおりです。原版とケース入力を準備した後、準備ケース、実行記録、比較結果が追加されます。

```text
rri-data/
  upstream/cui-1.4.2.7/
    source/1.4.2.7/
    source/Makefile_1_4_2_7
    cases/rectangle/input/
  cases/
  builds/  jax/  fortran/  verification/
  diagnostics/  evidence/
```

## 原版と公式入力を配置する

[ICHARMのRRI公式案内](https://www.icharm.pwri.go.jp/icharm/research/rri/index_j.html)から RRI-CUI 1.4.2.7 を取得し、配布物の条件を確認します。例として、展開したGUI ZIPの `RRI-CUI` ディレクトリを `cui` とした場合、`rectangle` の原版と入力を外部ルートへコピーします。

```bash
cui=/path/to/extracted/RRI_1_4_2_7_GUI_Beta/RRI-CUI
mkdir -p "$RRI_DATA_ROOT/upstream/cui-1.4.2.7/cases/rectangle/input"
mkdir -p "$RRI_DATA_ROOT/upstream/cui-1.4.2.7/source"
cp -R "$cui/source/1.4.2.7" "$RRI_DATA_ROOT/upstream/cui-1.4.2.7/source/"
cp "$cui/source/Makefile_1_4_2_7" "$RRI_DATA_ROOT/upstream/cui-1.4.2.7/source/"
cp "$cui/Project/rectangle/RRI_Input.txt" "$cui/Project/rectangle/location.txt" \
  "$RRI_DATA_ROOT/upstream/cui-1.4.2.7/cases/rectangle/input/"
cp -R "$cui/Project/rectangle/rain" "$cui/Project/rectangle/topo" \
  "$RRI_DATA_ROOT/upstream/cui-1.4.2.7/cases/rectangle/input/"
```

他の登録ケースも同じように必要な入力を配置します。配布条件は[利用条件](distribution.md)を参照してください。独自の配置を使う場合は `RRI_UPSTREAM_ROOT` に `source/` と `cases/` を含む既存ディレクトリの絶対パスを設定できます。

## 新しいJAX/Fortran比較を行う

リポジトリのルートで、まずJAX側の準備と計算を行います。

```bash
uv run rri-verify prepare rectangle
uv run rri-verify jax rectangle
```

同じ入力をIntel Fortranでも計算する場合は、Dockerイメージを一度用意してからhelperを実行します。

```bash
docker build --platform linux/amd64 \
  -t local/jax-rri-intel:0.1 -f docker/Dockerfile.intel docker
./scripts/ifx rectangle
```

既定イメージ名を使わない場合は、ビルド時に別タグを付け、起動時に `RRI_IFX_IMAGE` でそのタグを指定します。

```bash
docker build --platform linux/amd64 \
  -t my-rri-intel:local -f docker/Dockerfile.intel docker
RRI_IFX_IMAGE=my-rri-intel:local ./scripts/ifx rectangle
```

初回の `docker build` の出力はビルドを実行したターミナルに表示されます。Fortranソースのコンパイラ出力はビルド中は `RRI_DATA_ROOT/builds/.build-ID-*/build.log`、成功後は `RRI_DATA_ROOT/builds/ID/build.log` にあります。Fortran実行出力は `RRI_DATA_ROOT/fortran/CASE/ID/RUN/run.log` に保存されます。実際の `ID` と `RUN` は各実行が表示するパスで確認してください。

比較には各計算が表示した実行ディレクトリを渡します。`CASE`、`ID`、実行名は表示されたパスに置き換えてください。

```bash
uv run rri-verify compare --check \
  "$RRI_DATA_ROOT/jax/rectangle/ID/JAX_RUN" \
  "$RRI_DATA_ROOT/fortran/rectangle/ID/FORTRAN_RUN"
```

`rri-verify` は検証用コマンドです。モジュール形式でも同じ検証サブコマンドを実行できます。

```bash
uv run python -m rri.verification prepare rectangle
```

`./scripts/ifx` はデータルートをDockerコンテナに同じ絶対パスでマウントし、その中でFortran検証入口を実行します。準備ケースやJAX/Fortranの実行記録は `RRI_DATA_ROOT` 配下に保存されます。検証用JAX実行はNPZ系列、snapshot、checkpoint、依存関係を含むソース記録を保持し、`jax --resume` から再開できます。

`rri-verify compare --check` は、作成した `verification/compare-.../comparison.json` のパスを表示します。`thresholds` には各適用指標の `limit`（許容値）、`observed`（今回の指標値）、`passed`（判定）が入ります。rectangleでは共通の出力時刻における最大浸水深格子の `max_hs_absolute_m` と `max_hs_rmse_m` をそれぞれ1e-5 m以下か判定します。これは共通出力時刻の最大浸水深の比較であり、全時刻やRRI全機能の一致を示すものではありません。公式rectangleは河道セルが0で、この2指標の合格は河道流量・水位の検証を含みません。閾値と指標の定義は [`rri/verification/assessment.py`](../rri/verification/assessment.py) が基準です。実測値は実行環境や入力に応じて比較結果のJSONを確認してください。

`rri-verify check` は上記の外部 `rectangle` 入力を使った内部整合性確認です。比較結果は、使った入力・環境・ソースおよび判定条件の範囲内で解釈してください。

## 検証計算の再開と専用設定

`rri-verify jax` は登録ケースをNPZ系列、snapshot、checkpoint、実行時のソースと依存関係の記録とともに実行します。中断した計算を再開する場合は、同じ準備済み入力、実行ソース、`uv.lock`、計算環境、設定を使います。

```bash
uv run rri-verify jax rectangle \
  --resume "$RRI_DATA_ROOT/jax/rectangle/ID/RUN/checkpoint-000030.npz"
```

新しいrunディレクトリに先行するsnapshotを引き継ぎ、そこから計算を続けます。

積分と出力平均の診断設定は検証用 `jax CASE` に限定されます。例えば、Runge–Kutta重みの河道流量平均と河道流量誤差制御を組み合わせるには次のように指定します。

```bash
uv run rri-verify jax rectangle \
  --river-average runge-kutta --river-flux-tolerance 20 0.01
```

同じ検証コマンドで `--epsilon`、`--max-attempts`、`--absolute-error`、`--step-scale` も指定できます。これらは登録ケースの数値検討用設定で、通常の `rri run` のRRI入力とは別のインターフェースです。詳細と限界は[モデルと検証](model.md)を参照してください。

## 固定された校正・再生実験

`rri-verify calibrate` と `rri-verify replay` は、合成観測から粗度を推定して留保イベントで照合する固定検証実験です。Fortranの学習・留保runと、準備済み検証ケースが必要です。例えば次の順で実行します。

```bash
./scripts/ifx rectangle-cal-train-target rectangle-cal-holdout-target rectangle-cal-holdout
uv run rri-verify calibrate \
  --target-train "$RRI_DATA_ROOT/fortran/TRAIN_TARGET/ID/RUN" \
  --target-holdout "$RRI_DATA_ROOT/fortran/HOLDOUT_TARGET/ID/RUN"
./scripts/ifx --prepared "$RRI_DATA_ROOT/cases/rectangle-cal-holdout-fit/ID"
uv run rri-verify replay "$RRI_DATA_ROOT/calibration/RUN" \
  "$RRI_DATA_ROOT/fortran/rectangle-cal-holdout/ID/RUN" \
  "$RRI_DATA_ROOT/fortran/rectangle-cal-holdout-fit/ID/RUN"
```

これは固定ケースの検証実験で、任意のユーザー目的関数やパラメータ推定を受け付ける汎用APIではありません。研究用途のPython/JAX APIは後続リリースの設計課題です。[研究APIの設計方針](design/research-api-direction.md)

## 実行記録の保存先

検証実行の比較表、環境、入力・ソース指紋、checkpointと補助出力は `RRI_DATA_ROOT` に保存されます。[モデルと検証の詳細](model.md)
