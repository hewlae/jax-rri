# 検証・追試

このページでは、各自の環境で同じ検査を実行し、判定を読み取る方法を説明します。対象を選ぶときは[計算範囲・検証目的と版別の結果](verification/README.md)、数値の意味は[比較指標と判定基準](verification/criteria.md)を参照してください。自分の `RRI_Input.txt` を使う[通常実行](../README.md#自分の-rri_inputtxt-を実行する)には原版や検証用の設定は不要です。

## できることと必要な資産

| 目的 | 手元に用意するもの |
| --- | --- |
| [pytest](README.md#開発者向けテスト)・[同梱参照値との比較](#同梱参照値で照合する) | ソースと Python の依存関係のみ |
| [JAX の内部検査](#jax-の内部検査)・[通常実行の検査](#通常実行の入出力を確認する) | 外部データルートと公式 `rectangle` 入力。入出力の保存物検査には原版と Docker も必要 |
| [合成流域](#合成河道付き小流域を原版と比較する)・[乱数入力](#乱数入力を一括で比較する) | 外部データルート、原版ソース、Makefile、Docker |
| [公式ケース](#新しいjaxfortran比較を行う)・[校正と再生](#固定された校正再生実験) | 合成流域と同じものに加え、対象の公式入力。校正は `rectangle` から生成 |
| [局所比較](#原版と同じ内部状態から計算する) | 合成流域と同じものに加え、グループによって `rectangle` または `solo30s` 入力 |
| [実流域の数値感度](#実流域の数値感度を調べる) | `solo30s` の局所比較と同じものと、完了した `local basin` の実行ディレクトリ |

「登録ケース」は `rectangle` など、`rri-verify` が名前で扱える入力条件です。各自の環境で最初から参照値を生成できます。原版や公式入力の[利用条件](distribution.md)を確認してください。追試で利用者が取得する原版と公式入力、および手元で生成するビルドと計算結果は、リポジトリ外のデータルートに置きます。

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

[ICHARMのRRI公式案内](https://www.icharm.pwri.go.jp/icharm/research/rri/index_j.html)から RRI-CUI 1.4.2.7 を取得し、配布物の条件を確認します。配布条件の詳細は[利用条件](distribution.md)を参照してください。

次の例では原版ソースと3ケースの入力をまとめてコピーします。`cui` を展開した GUI ZIP 内の `RRI-CUI` の絶対パスに変更し、リポジトリのルートで実行してください。既存のファイルが混ざるとケース ID が変わるため、新しいデータルートを使い、`RRI_UPSTREAM_ROOT` は未設定にします。コピー先の `upstream/cui-1.4.2.7` が既に存在すると処理が止まります。`rectangle` だけを試す場合は、下の `for name in rectangle solo15s solo30s; do` を `for name in rectangle; do` に変更できます。

各ケースで使うのは `RRI_Input.txt`、`location.txt`、`rain/rain.dat` と次の地形3ファイルの計6件です。`solo15s` は設定に合わせてコピー先で2件の名前を変えます。標高が変わるため `demAdjust2` は実行せず、配布時の内容をそのまま使います。

| ケース | 配布物の `topo/` からコピーするファイル | コピー先での変更 |
| --- | --- | --- |
| `rectangle` | `acc.txt`、`adem.txt`、`adir.txt` | なし |
| `solo15s` | `acc.txt`、`dem.txt`、`dir.txt` | `dem.txt` → `adem.txt`、`dir.txt` → `adir.txt` |
| `solo30s` | `acc_mod.txt`、`adem.txt`、`dir_mod.txt` | なし |

```bash
cui=/path/to/extracted/RRI_1_4_2_7_GUI_Beta/RRI-CUI
(
  set -eu
  unset RRI_UPSTREAM_ROOT
  upstream="${RRI_DATA_ROOT:?}/upstream/cui-1.4.2.7"
  mkdir -p "$RRI_DATA_ROOT/upstream"
  mkdir "$upstream"
  mkdir "$upstream/source"
  cp -R "$cui/source/1.4.2.7" "$upstream/source/"
  cp "$cui/source/Makefile_1_4_2_7" "$upstream/source/"

  for name in rectangle solo15s solo30s; do
    src="$cui/Project/$name"
    dst="$upstream/cases/$name/input"
    mkdir -p "$upstream/cases/$name"
    mkdir "$dst"
    mkdir "$dst/rain" "$dst/topo"
    cp "$src/RRI_Input.txt" "$src/location.txt" "$dst/"
    cp "$src/rain/rain.dat" "$dst/rain/"
    case "$name" in
      rectangle) cp "$src/topo/acc.txt" "$src/topo/adem.txt" "$src/topo/adir.txt" "$dst/topo/" ;;
      solo15s)
        cp "$src/topo/acc.txt" "$dst/topo/"
        cp "$src/topo/dem.txt" "$dst/topo/adem.txt"
        cp "$src/topo/dir.txt" "$dst/topo/adir.txt"
        ;;
      solo30s) cp "$src/topo/acc_mod.txt" "$src/topo/adem.txt" "$src/topo/dir_mod.txt" "$dst/topo/" ;;
    esac
    uv run --locked rri-verify prepare "$name"
  done
)
```

`prepare` が表示するパスの末尾を下表と照合してください。ID が異なる場合は計算前に、余分なファイルや改行変換の有無、コピー元とファイル名を確認してください。

| ケース | 期待する ID |
| --- | --- |
| `rectangle` | `47a8a1ec9e70a481` |
| `solo15s` | `487eb4600f31459e` |
| `solo30s` | `f5e8f559599feb5b` |

独自の配置を使う場合は `RRI_UPSTREAM_ROOT` に `source/` と `cases/` を含む既存ディレクトリの絶対パスを設定できます。

## 新しいJAX/Fortran比較を行う

リポジトリのルートで JAX の計算を行います。上の手順で `prepare` が済んでいれば、最初のコマンドは省略できます。

```bash
uv run --locked rri-verify prepare rectangle
uv run --locked rri-verify jax rectangle
```

同じ入力をIntel Fortranでも計算する場合は、Dockerイメージを一度用意してから `./scripts/ifx` を実行します。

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
uv run --locked rri-verify compare --check \
  "$RRI_DATA_ROOT/jax/rectangle/ID/JAX_RUN" \
  "$RRI_DATA_ROOT/fortran/rectangle/ID/FORTRAN_RUN"
```

`rri-verify` は検証用コマンドです。モジュール形式でも同じ検証サブコマンドを実行できます。

```bash
uv run --locked python -m rri.verification prepare rectangle
```

`./scripts/ifx` はデータルートをDockerコンテナに同じ絶対パスでマウントし、その中でFortran の検証コマンドを実行します。準備ケースやJAX/Fortranの実行記録は `RRI_DATA_ROOT` 配下に保存されます。検証用の JAX 実行では NumPy の配列ファイル（NPZ）に時系列、比較時刻の格子出力（snapshot）、再開用の内部状態（checkpoint）を保存します。ソースと依存関係も記録します。

`compare --check` の結果は、表示された `verification/compare-…/comparison.json` にあります。`thresholds` で各指標の `observed`（比較で得た指標値）、`limit`（上限）、`passed`（合否）を確認します。`rectangle` では最大浸水深の2指標を判定し、河道は対象外です。[公式ケースの判定基準](verification/criteria.md#公式ケース)

計算が完了しても、基準を超えた場合や判定基準がない場合、`--check` は結果を保存して非ゼロで終了します。比較に必要な入力の不一致や計算の中断で比較を実施できなかった場合は、合否を判断できません。`--check` を省くと比較表を作成しても閾値超過を終了コードには反映しません。

### Solo 川の全期間比較

[公式入力の配置と ID の確認](#原版と公式入力を配置する)を済ませ、上の `rectangle` の計算・比較コマンドでケース名と実行パスを `solo30s` または `solo15s` に置き換えます。原版ソースと Docker イメージは共通です。

どちらも360時間の計算です。原版の実行には長時間かかるため、まず1ケースずつ実行してください。既存の参照を再利用するときは、対応する Fortran 実行ディレクトリを `compare` の第2引数に指定します。完了状態と入力ハッシュの一致を確認するほか、`run.json` で原版の版とビルド条件を確認してください。[全期間の比較結果](verification/README.md#solo-川の全期間比較)

#### 差が大きい時刻とセルを調べる

比較に使った実行ディレクトリと入力を残した状態で、次の例に `comparison.json` のパスを渡します。内部河道流量は m³/s、最大浸水深は m、時刻は計算開始からの秒数、行・列は1始まりです。

```bash
uv run --locked python - "$RRI_DATA_ROOT/verification/compare-XXXXXXXX/comparison.json" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np
from rri.domain import load_case
from rri.verification.comparison.results import load_snapshot

report = json.loads(Path(sys.argv[1]).read_text())
run, work = Path(report["jax_run"]), Path(report["run"]) / "work"
meta = json.loads((run / "run.json").read_text())["case"]
case = load_case(run.parents[3] / "cases" / meta["case"] / meta["case_id"] / "input")
internal = case.graph.river_cell[~case.graph.river_outlet]
cells = np.argwhere(case.slope_index >= 0)[internal]
rows, cols = cells.T
q, ref = [], []
hs_jax = np.zeros(case.shape)
hs_ref = np.zeros(case.shape)
for index, step in enumerate(case.snapshots, 1):
    actual, expected = load_snapshot(run, work, index, step)
    q.append(actual["qr"][rows, cols])
    ref.append(expected["qr"][rows, cols])
    hs_jax = np.maximum(hs_jax, actual["hs"])
    hs_ref = np.maximum(hs_ref, expected["hs"])

delta = np.abs(np.asarray(q) - np.asarray(ref))
limit = report["thresholds"]["river_q_max_abs_m3s"]
assert delta.max() == limit["observed"]
t, c = np.unravel_index(delta.argmax(), delta.shape)
over = delta > limit["limit"]
print("seconds, row, column", case.snapshots[t] * case.dt, rows[c] + 1, cols[c] + 1)
print("Fortran, JAX, absolute difference", ref[t][c], q[t][c], delta[t, c])
print("pairs over limit, total pairs", over.sum(), over.size)
print("distinct cells, distinct times over limit", over.any(axis=0).sum(), over.any(axis=1).sum())

peak = report["thresholds"]["max_hs_absolute_m"]
diff = np.where(case.slope_index >= 0, hs_jax - hs_ref, 0)
assert np.abs(diff).max() == peak["observed"]
for row, col in np.argwhere(np.abs(diff) > peak["limit"]):
    print("row, column, peak depth difference (JAX - Fortran)", row + 1, col + 1, diff[row, col])
PY
```

超過数は最大絶対差の上限を個々のセル・時刻に当てて、差の広がりを見るために集計します。合否は従来どおり、[最大絶対差と RMSE](verification/criteria.md#公式ケース)で判定します。

## JAX の内部検査

公式の `rectangle` 入力と外部データルートを用意します。派生ケースはコマンドが生成します。

```bash
uv run --locked rri-verify check
```

表示された `verification/run-…/` の `verification.json` を開きます。有限差分との比較は `finite_difference`、刻みの細分化は `refinement_passed` と `coupling_refinement_passed`、再開は `restart` を確認します。原版との比較は含みません。[内部検査の項目と限界](verification/research.md#jax-内の検査)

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

[固定合成ケースと乱数ケースの判定基準](verification/criteria.md#固定合成ケースと乱数ケース)に、比較時刻・出力の丸め幅・水収支の読み方をまとめています。ケースの生成条件は [cases/synthetic.py](../rri/verification/cases/synthetic.py) を参照してください。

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

生成条件は [`cases/random.py`](../rri/verification/cases/random.py) を参照してください。

## 原版と同じ内部状態から計算する

[合成流域用の原版ソース](#合成河道付き小流域を原版と比較する)と Docker の ifx イメージを準備します。原版は RRI-CUI 1.4.2.7 の指定配布ファイル一式と Makefile を使用します。内部値の記録位置は版に依存するため、実行前にファイル一覧と内容を検査します。改行変換や余分なファイルにも注意してください。

```sh
uv run --locked rri-verify local river
```

| コマンド末尾 | 調べる処理 | 追加で用意する入力 |
| --- | --- | --- |
| `river` | [R02 河道の流向と乾湿・水面標高の丸め](verification/river.md) | なし |
| `surface` | [S01〜S04 斜面流、I01 浸透](verification/surface.md) | なし |
| `rk` | [T03 適応刻みの採否と負値処理](verification/rk.md) | なし |
| `grid` | [G02 格子初期化、R03 河道流出口](verification/grid.md) | `rectangle` |
| `coupling` | [X01・X02 交換、F01 降雨フレーム](verification/coupling.md) | `rectangle` |
| `outer` | [T05・T05-shared 水深の引き継ぎ、G-minimum 最小刻み](verification/outer.md) | `rectangle` |
| `linked` | [T04-evidence 降雨から排水までの連成](verification/linked.md) | `rectangle` |
| `basin` | [A-hydraulic 実流域の河道網](verification/basin.md) | `solo30s` |

8グループで17項目です。上の例の `river` を表のグループ名に置き換えて個別に実行します。初めての場合は原版ソースだけで動く `river` から始めてください。`basin` は共通状態を作るため JAX で先に2,137ステップ進めるので時間がかかります。[公式入力の配置手順](#原版と公式入力を配置する)で `solo30s` の6ファイルを用意し、ケース ID を確認してください。

各実行は `RRI_DATA_ROOT/verification/local-グループ名-…/` に入力を作り、Docker で原版に内部値の記録処理を加えた参照計算を実行します。原版の配布ファイルは書き換えません。未変更の原版のコンパイル結果だけを、ソース・コンパイラ・フラグ・イメージが一致する場合に再利用します。保存済みの参照出力は不要です。

実行先にある `comparison.json` の `status` が `passed` なら全判定に合格、`failed` なら `result.failures` に不一致があり、`error` なら検査を完了できていません。中断された `running` も合格に含めません。失敗時は実行先の `ifx.log` と個別のビルドログを確認してください。入力・ソースの識別情報と実行環境は同じ JSON に残ります。生成された原版のコピーやバイナリを含むため、実行ディレクトリは公開しないでください。

[水理量の判定](verification/criteria.md#水理量の判定)には、G-minimum、T04-evidence、A-hydraulic で使う量ごとの許容値を記載しています。

### 実流域の数値感度を調べる

[実流域の感度診断](verification/sensitivity.md)は、完了した `rri-verify local basin` の実行ディレクトリを使います。比較が `passed` または `failed` の場合に実行できます。`error` と `running` は対象外です。元の実行と同じ公式 `solo30s` 入力・原版ソースと、Docker の ifx 環境を用意してください。記録済みの状態を使うため、開始状態までの計算を繰り返しません。

初回は `uv run --locked rri-verify local basin` を実行します。不一致で非ゼロ終了した場合も、表示された `Local basin:` の後のパスを確認し、下の `basin_run_dir` に指定します。

```sh
basin_run_dir="$RRI_DATA_ROOT/verification/local-basin-XXXXXXXX"
uv run --locked rri-verify sensitivity "$basin_run_dir"
```

結果は新しい `RRI_DATA_ROOT/verification/local-sensitivity-…/comparison.json` に保存されます。`completed` は診断完了、`error` は診断失敗を表します。診断で追加するファイルは1回あたり約1 GiBです。原版の複製と公式入力を含むため、実行ディレクトリは公開しないでください。診断に合否閾値はなく、既存の17項目の判定は変わりません。

### 同梱参照値で照合する

`uv run --locked pytest tests/physics/test_fortran_reference.py` で、[河道](verification/river.md)の345状態、[斜面流・浸透](verification/surface.md)の29条件（計87状態）、[適応刻み](verification/rk.md)の9通りの採否条件と負値の処理を検査できます。合成入力を再生成し、入力と復元した出力のハッシュを確認して、原版を実行した場合と同じ判定処理を通します。原版や Docker は不要です。

### R02 の参照値を再生成する

[河道の参照値](../tests/fixtures/river-reference.json)には、記録処理を加えた場合と加えない場合の Intel Fortran の計算結果が含まれます。

参照値を新たに計算する場合は、上記の準備後に `uv run --locked rri-verify local river` を実行します。表示された `local-river-…` の実行ディレクトリを `local_river_run_dir` に設定し、計算結果を別ファイルに書き出します。

```sh
uv run --locked python scripts/export_river_reference.py "$local_river_run_dir" > "$local_river_run_dir/river-reference.json"
diff -u tests/fixtures/river-reference.json "$local_river_run_dir/river-reference.json"
```

### 斜面流・浸透と適応刻みの参照値を再生成する

`uv run --locked rri-verify local surface` と `uv run --locked rri-verify local rk` を順に実行します。表示された実行ディレクトリをそれぞれ `surface_dir` と `rk_dir` に設定してから、次を実行します。

```sh
uv run --locked python scripts/export_local_reference.py surface "$surface_dir" > "$surface_dir/surface-reference.json"
diff -u tests/fixtures/surface-reference.json "$surface_dir/surface-reference.json"
uv run --locked python scripts/export_local_reference.py rk "$rk_dir" > "$rk_dir/rk-reference.json"
diff -u tests/fixtures/rk-reference.json "$rk_dir/rk-reference.json"
```

いずれの書き出しにも合格した実行記録を使います。JSON に差があれば、入力、ifx の版・フラグ、記録処理の有無と判定結果を確認してから更新を判断してください。実行ディレクトリには原版のコピーやバイナリが含まれるため公開しないでください。

## 通常実行の入出力を確認する

[入出力の検査](verification/native-io.md)には、入力の拒否・上書き保護、通常実行の逐次出力、検証用に保存した格子と観測系列の整合検査があります。これらは局所比較17項目とは別に実行します。

## 検証計算の再開と専用設定

`rri-verify jax` は登録ケースをNPZ系列、snapshot、checkpoint、実行時のソースと依存関係の記録とともに実行します。中断した計算を再開する場合は、同じ準備済み入力、実行ソース、`uv.lock`、計算環境、設定を使います。

```bash
uv run --locked rri-verify jax rectangle \
  --resume "$RRI_DATA_ROOT/jax/rectangle/ID/RUN/checkpoint-000030.npz"
```

新しいrunディレクトリに先行するsnapshotを引き継ぎ、そこから計算を続けます。

積分と出力平均の診断設定は検証用 `jax CASE` に限定されます。例えば、Runge–Kutta重みの河道流量平均と河道流量誤差制御を組み合わせるには次のように指定します。

```bash
uv run --locked rri-verify jax rectangle \
  --river-average runge-kutta --river-flux-tolerance 20 0.01
```

同じ検証コマンドで `--epsilon`、`--max-attempts`、`--absolute-error`、`--step-scale` も指定できます。これらは登録ケースの数値検討用設定で、通常の `rri run` のRRI入力とは別のインターフェースです。各設定の意味は[モデル仕様](model.md#積分と勾配)を参照してください。

## 固定された校正・再生実験

`rri-verify calibrate` と `rri-verify replay` は、合成観測から粗度を推定して留保イベントで照合する固定検証実験です。公式 `rectangle` の入力と原版、Docker イメージを用意します。最初のコマンドで、推定に使う降雨と評価専用の別降雨の合成観測（名前の末尾が `-target` の2ケース）、別降雨で粗度を変更する前の結果（`rectangle-cal-holdout`）を原版で生成します。

```bash
./scripts/ifx rectangle-cal-train-target rectangle-cal-holdout-target rectangle-cal-holdout
uv run --locked rri-verify calibrate \
  --target-train "$RRI_DATA_ROOT/fortran/rectangle-cal-train-target/ID/RUN" \
  --target-holdout "$RRI_DATA_ROOT/fortran/rectangle-cal-holdout-target/ID/RUN"
./scripts/ifx --prepared "$RRI_DATA_ROOT/cases/rectangle-cal-holdout-fit/ID"
uv run --locked rri-verify replay "$RRI_DATA_ROOT/calibration/RUN" \
  "$RRI_DATA_ROOT/fortran/rectangle-cal-holdout/ID/RUN" \
  "$RRI_DATA_ROOT/fortran/rectangle-cal-holdout-fit/ID/RUN"
```

`ID` と `RUN` はそれぞれの実行で表示された値に置き換えます。`calibrate` が表示するディレクトリの `calibration.json` で `holdout.fortran_input` を確認し、そのディレクトリを `./scripts/ifx --prepared` に渡します。

`replay` が表示する `fortran-replay.json` で、`baseline.normalized_mse` と `fit.normalized_mse` を比較します。`improved` が `false` の場合も処理は正常終了します。[この実験で確認できる範囲](verification/research.md#合成観測による粗度推定)

## 実行記録の保存先

実行結果を報告するときは、JAX-RRI のコミット（`git rev-parse HEAD`）、入力・原版の版、設定、比較した量と判定を記録します。以下は `RRI_DATA_ROOT` からの相対パスです。

| 確認したいこと | 参照先 |
| --- | --- |
| 登録ケースの生成条件と入力ハッシュ | `cases/CASE/ID/manifest.json` |
| 実行の完了状態、計算環境、ビルドやソースの情報 | `jax/CASE/ID/RUN/run.json` と `fortran/CASE/ID/RUN/run.json` |
| 流域の出力比較 | `verification/compare-…/comparison.json` の `thresholds` |
| 局所比較 | `verification/local-…/comparison.json` の `status` と `result` |
| JAX 内の検査 | `verification/run-…/verification.json` |
| 粗度の校正と原版での再生 | `calibration/run-…/calibration.json` と `verification/replay-…/fortran-replay.json` |

原版の複製や公式入力、ローカルの絶対パスを含む場合があります。結果を共有するときは[利用条件](distribution.md)を確認し、必要な集計値と再生成の条件を抜き出してください。
