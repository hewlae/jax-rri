# 検証・追試

この文書は、RRI利用者向けの通常実行ではなく、登録ケースを準備し、JAX計算とFortran参照を比較する手順です。自分の `RRI_Input.txt` を実行するだけなら `RRI_DATA_ROOT` や原版ファイルは不要です。[通常実行](../README.md#自分の-rri_inputtxt-を実行する)を参照してください。

検証と実行記録の設計については[再現性の設計方針](design/reproducibility.md)を参照してください。

## できることと必要な資産

公開されたコードと公式配布物を使い、登録ケースの新しいJAX計算、必要に応じてFortran計算、両者の比較を行えます。原版、入力データ、ビルド、計算結果はリポジトリ外の `RRI_DATA_ROOT` に置きます。公式データの利用条件は個別に確認し、データをリポジトリへ追加しないでください。

公式配布物の `rectangle` 入力とRRI-CUI原版があれば、新しいJAX/Fortran比較を実施できます。比較では同じ入力でFortranを新たに計算し、その出力を参照として使うため、過去に保存した比較資産は必要ありません。[局所比較](#原版と同じ内部状態から計算する)も参照値を新たに生成します。過去の実行時に保存した原版や入力、参照出力は同梱しません。

原版ソースだけで行う短い河道付き合成流域の比較手順は、[合成河道付き小流域](#合成河道付き小流域を原版と比較する)を参照してください。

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

## 合成河道付き小流域を原版と比較する

公式 `rectangle` の追試に加え、公開リポジトリには短い河道付き合成ケースが8件あります。8セルすべてが斜面で、そのうち4セルが河道（流出口を除く内部河道3セル）です。ケース入力はコマンドが生成するため、外部データルートにはRRI-CUI 1.4.2.7の `source/1.4.2.7/` と `source/Makefile_1_4_2_7` だけを配置します。上記「外部データルートを準備する」の環境設定に続け、公式配布物から次のようにコピーします（`cui` は展開した `RRI-CUI` ディレクトリ）。

```bash
cui=/path/to/extracted/RRI_1_4_2_7_GUI_Beta/RRI-CUI
mkdir -p "$RRI_DATA_ROOT/upstream/cui-1.4.2.7/source"
cp -R "$cui/source/1.4.2.7" "$RRI_DATA_ROOT/upstream/cui-1.4.2.7/source/"
cp "$cui/source/Makefile_1_4_2_7" "$RRI_DATA_ROOT/upstream/cui-1.4.2.7/source/"
```

JAX と原版 Fortran を同じ合成入力で実行します。ケースは名前で明示してください。Dockerイメージの準備方法は上の `rectangle` 手順と同じです。

| ケース | 確認する条件 |
| --- | --- |
| `synthetic-coupled` | 湿潤初期値、運動波、降雨・浸透・河道交換 |
| `synthetic-confluence` | 2本の上流河道から同じ下流河道への流入 |
| `synthetic-diffusion` | 拡散波でD8の流下方向以外の斜面辺にも流れが生じる |
| `synthetic-dry-start` | 乾燥初期値から降雨で湿潤化し、河道流量が生じる |
| `synthetic-still-dry` | 乾燥・無降雨で水深と流量がゼロのまま |
| `synthetic-no-infiltration` | 降雨と流出がある条件で浸透貯留はゼロ |
| `synthetic-levee` | 同じステップで堤防による遮断と河道からの越流が生じる |
| `synthetic-retry` | 河道積分が初回の内部刻みを棄却し、縮めて受理する |

```bash
case_name=synthetic-coupled
uv run --locked rri-verify prepare "$case_name"
uv run --locked rri-verify jax "$case_name"
./scripts/ifx "$case_name"
uv run --locked rri-verify compare --check \
  "$RRI_DATA_ROOT/jax/$case_name/ID/JAX_RUN" \
  "$RRI_DATA_ROOT/fortran/$case_name/ID/FORTRAN_RUN"
```

`ID` と `JAX_RUN` / `FORTRAN_RUN` は、各コマンドが表示する実際の実行パスに置き換えます。準備ケースは `RRI_DATA_ROOT/cases/CASE/ID/`、計算成果物は対応する `jax/` または `fortran/` 以下にあります。各runの `run.json` と準備ケースの `manifest.json` に実行・入力・ソース情報が記録され、比較指標は表示された `comparison.json` で確認できます。追試にはリポジトリのコミット（`git rev-parse HEAD`）、公式原版の版、コンパイラ環境、各runパスを控えてください。

全ケースで外部刻み300秒を24ステップ（2時間）進みます。降雨量と初期貯留量は入力生成条件から計算し、各実行の水収支を確認します。乾燥・無降雨ケースでも所定の格子・観測・貯留の出力がすべて必要です。比較対象と許容値は次のとおりです。

| 比較対象 | 範囲・時刻 | 許容値 |
| --- | --- | --- |
| `hs`（斜面浸水深） | 全8セル、1800・3600・5400・7200秒 | 最大絶対差 5e-6 m |
| `hr`（河道水深）・`qr`（河道流量） | 内部河道3セル、1800・3600・5400・7200秒 | 最大絶対差はそれぞれ 5e-6 m、5e-6 m³/s |
| 観測出力の水深・流量 | 2地点で3600秒・7200秒 | 最大絶対差はそれぞれ 5e-6 m、5e-6 m³/s |
| 水収支残差 | 各モデル、24ステップ | 1e-9 m³以内 |
| 累積雨量・流出量・貯留量 | `E15.7` の各印字値 | 比 `絶対差 / (0.5×10^(表示指数−7) m³ + 1e-12 m³)` が1以下 |

水深・流量の許容差はFortran `F14.5` 印字の半桁に相当します。流量は直前300秒間の河道区間平均で、瞬間値ではありません。`hr` は河床基準の水深であり、標高基準の水位とは異なります。水収支の許容値は、約千m³規模を24ステップ積算する際の倍精度の丸めに余裕を持たせた値です。

合成ケースの合格が示す範囲は、使用した設定・期間・出力時刻における実装間の一致です。実流域の精度、任意の地形や入力、長時間計算、全RRI機能の妥当性を保証するものではありません。

合成ケースの定義は [`synthetic_basin.py`](../rri/verification/synthetic_basin.py)、比較条件と判定処理は [`rri/verification/synthetic_comparison.py`](../rri/verification/synthetic_comparison.py) を参照してください。

### 乱数入力を一括で比較する

固定ケースと同じ 2×4 格子、計算期間、出力時刻、比較許容値で、河道の向きと斜面の接続、標高、初期水深・浸透量、降雨、河道粗度、透水係数、河岸高を変えます。生成器の版、seed、index から同じ入力を再生成できます。seed と index はそれぞれ 0〜4294967295 の整数です。1回の sweep は最大10,000件で、`--start` の既定値は0です。実行には上と同じ RRI-CUI 原版ソース、Makefile、Dockerイメージが必要です。

```bash
uv run --locked rri-verify sweep --seed 20261215 --count 100
```

例えば index 42 だけを実行する場合は次のように指定します。

```bash
uv run --locked rri-verify sweep --seed 20261215 --start 42 --count 1
```

同じ1件を個別に実行するときは、版・seed・index を含むケース名を指定します。

```bash
case_name=synthetic-random-v1-20261215-42
uv run --locked rri-verify prepare "$case_name"
uv run --locked rri-verify jax "$case_name"
./scripts/ifx "$case_name"
uv run --locked rri-verify compare --check \
  "$RRI_DATA_ROOT/jax/$case_name/ID/JAX_RUN" \
  "$RRI_DATA_ROOT/fortran/$case_name/ID/FORTRAN_RUN"
```

`ID` と `JAX_RUN` / `FORTRAN_RUN` は各実行が表示した値に置き換えます。sweep は `RRI_DATA_ROOT/verification/sweep-…/summary.json` に seed、生成器の版、index、ケース名、実行先、判定とエラーを記録します。各比較の詳細は記録された比較結果を参照してください。Fortran のバッチ出力は同じ sweep ディレクトリの `batch-*` に保存されます。

`totals` の `prepared` は準備できた件数、`compared` は比較した件数です。`success` と `failed` は比較の合否、`uncompared` は比較できなかった件数、`preparation_failed` は準備失敗件数です。全件が合格すると `summary.json` のパスを表示します。準備・実行の失敗、未比較、閾値超過があれば、サマリーを保存して非ゼロで終了します。原因は各ケースとバッチの記録で確認できます。

生成条件は [`random_basin.py`](../rri/verification/random_basin.py) を参照してください。

## 原版と同じ内部状態から計算する

[合成流域用の原版ソース](#合成河道付き小流域を原版と比較する)と Docker の ifx イメージを準備します。原版は RRI-CUI 1.4.2.7 の指定配布ファイル一式と Makefile を使用します。内部値の記録位置は版に依存するため、実行前にファイル一覧と内容を検査します。改行変換や余分なファイルにも注意してください。

```sh
uv run --locked rri-verify local river
```

| コマンド末尾 | 調べる処理 | 追加で用意する入力 |
| --- | --- | --- |
| `river` | [R02 河道の流向と乾湿](verification/river.md) | なし |
| `surface` | [S01〜S04 斜面流、I01 浸透](verification/surface.md) | なし |
| `rk` | [T03 適応刻みの採否と負値処理](verification/rk.md) | なし |
| `grid` | [G02 格子初期化、R03 河道流出口](verification/grid.md) | `rectangle` |
| `coupling` | [X01・X02 交換、F01 降雨フレーム](verification/coupling.md) | `rectangle` |
| `outer` | [T05・T05-shared 水深の引き継ぎ、G-minimum 最小刻み](verification/outer.md) | `rectangle` |
| `linked` | [T04-evidence 降雨から排水までの連成](verification/linked.md) | `rectangle` |
| `basin` | [A-hydraulic 実流域の河道網](verification/basin.md) | `solo30s` |

8グループで17項目です。上の例の `river` を表のグループ名に置き換えて個別に実行します。初めての場合は原版ソースだけで動く `river` から始めてください。`basin` は共通状態を作るため JAX で先に2,137ステップ進めるので時間がかかります。`solo30s` の配置は[公式入力の手順](#原版と公式入力を配置する)にあるコピー元とコピー先の `rectangle` をともに `solo30s` に置き換えます。入力用ディレクトリには指定した4点だけを置き、出力用の `out/` は含めません。

各実行は `RRI_DATA_ROOT/verification/local-グループ名-…/` に入力を作り、Docker で原版に内部値の記録処理を加えた参照計算を実行します。原版の配布ファイルは書き換えません。未変更の原版のコンパイル結果だけを、ソース・コンパイラ・フラグ・イメージが一致する場合に再利用します。保存済みの参照出力は不要です。

実行先にある `comparison.json` の `status` が `passed` なら全判定に合格、`failed` なら `result.failures` に不一致があり、`error` なら検査を完了できていません。中断された `running` も合格に含めません。失敗時は実行先の `ifx.log` と個別のビルドログを確認してください。入力・ソースの識別情報と実行環境は同じ JSON に残ります。生成された原版のコピーやバイナリを含むため、実行ディレクトリは公開しないでください。

### 水理量の判定

G-minimum、T04-evidence、A-hydraulic では、[量別の許容値](../rri/verification/local/hydraulic.py)を各要素に適用します。絶対差が「絶対許容値」と「相対許容値 × 原版の値の絶対値」の大きい方以下かを調べます。水深と体積に同じ尺度を使うため、体積と体積誤差の絶対許容値には各セルの参照面積を掛けます。流量は原版の絶対値がゼロ付近の許容幅を超えれば符号も照合します。時刻・採否・降雨の選択など、項目ごとに完全一致やビット一致を要求する箇所もあります。

これらは旧局所試験で定めた浮動小数点の回帰判定値です。小さい水深や流量には絶対差、大きな値には相対差を許容し、一部セルの不一致も残します。実測値に対する精度や長期の流域計算の合否を示すものではありません。各試験の判定対象と、診断のために記録するだけの量は上の表のリンク先を参照してください。

## 通常実行の入出力を確認する

[入出力の検査](verification/native-io.md)には、入力の拒否・上書き保護、通常実行の逐次出力、検証用に保存した格子と観測系列の整合検査があります。これらは局所比較17項目とは別に実行します。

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
