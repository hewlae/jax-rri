# 研究用 API で地点系列・終端状態と勾配を求める

開発版の `rri.research` から、流量や河道水深を使う目的関数を Python で定義できます。API は試験提供中です。v0.3.0 には含まれません。RRI 形式のファイル出力を得たい場合は[通常実行](../README.md)を使ってください。

## 合成流域で試す

リポジトリのルートで実行します。原版、外部データ、Docker は不要です。

```sh
uv run --locked python examples/research_window.py
uv run --locked python examples/research_analysis.py
```

[地点系列の例](../examples/research_window.py)は8セルの流域で下流1地点を選び、次の二つの損失と微分を表示します。

1. 2時間の流量を 0.1 m³/s で割り、1からの偏差の二乗を平均します。斜面粗度の一様倍率で逆モード微分します。
2. 冒頭20分の河道水深に対して 0.1 m を使って同様に損失を作り、初期河道水深の一様倍率で順モード微分します。その終端状態から計算を続け、開始25分後の水深を表示します。

どちらも倍率1での感度です。目標値は例示用で、推定や観測の同化は行いません。

[途中で条件を変える例](../examples/research_analysis.py)は同じ流域で30分間の助走を共有し、左側2列の斜面粗度を変えます。45分時点で1セルの河道水深を5%増やし、60分時点の平均河道水深を粗度倍率で微分します。平均は流出口を除き、有効河道面積で重み付けします。

## 自分の入力を使う

流出口以外の河道セルに観測点を置きます。地点ファイルの名前で選ぶ場合は観測点出力を有効にします。格子位置を直接指定する場合は地点ファイルがなくても使えます。公式例の `rectangle` は河道がないので、この例には使えません。

```python
from rri.research import prepare

model = prepare("my-case/RRI_Input.txt", gauges=["downstream"])
window = model.run(model.start(), model.steps)
window.check()
print(model.gauge_names, window.time_seconds, window.discharge[:, 0])
```

`prepare` は入力を一度読み、計算に使用する JAX の設定をプロセス全体で CPU・倍精度にします。JAX の初期化や配列作成の前に呼んでください。相対パスは通常実行と同様に制御ファイルの位置を基準に解決します。参照先はその外にも置けるため、信頼できる入力を使ってください。RRI の出力ファイルは書きません。

- `gauges` は地点名、地点名の並び、または `{"middle": (2, 2), "downstream": (2, 3)}` のような辞書です。辞書では各地点を **1始まりの（行, 列）** で指定します。これらの位置は合成例のものです。自分の格子に合わせて変更してください。省略時は地点ファイルの全地点を入力順に選びます。
- 出力列は指定順です。空の選択、名前の重複、特定できない地点、河道以外の点と流出口は拒否します。辞書で同じ位置を二度選んだり、既存の地点名に異なる位置を割り当てたりすることもできません。
- `model.dt` は外部刻み（秒）、`model.steps` は全ステップ数です。`model.run(start, stop)` は開始位置を含み、終了位置を含まない範囲を進めます。`stop` は計算開始からの累積ステップ数です。
- `window.discharge` は直前の外部刻みの平均流量（m³/s）、`window.stage` は刻み終端の河床からの水深（m）です。どちらも形状は（ステップ数, 選択地点数）です。`window.time_seconds` は終端の経過秒です。時系列を間引いても流量の平均区間は変わりません。
- `window.storage` は各時刻の流域全体の累積降雨、累積流出、貯留量、収支残差、斜面貯留、河道貯留、累積浸透の順です（m³）。
- `window.end.river_depth` は終端時刻の全河道セルの水深（m）です。`model.river_depth` は入力時の初期値です。

## 格子上の位置と配列を対応させる

`model.slope_cells` と `model.river_cells` は、有効斜面と河道の各配列に対応する（行, 列）の一覧です。左上を (1, 1) とし、右に列、下に行が増えます。河道の配列には流出口も含みます。`model.river_outlet` で流出口を識別し、`model.river_storage_area` で河道貯留の換算に使う有効面積（m²）を取得できます。

流向に沿って集水域を分けるには `model.d8_downstream` を使います。各斜面セルの流下先を `model.slope_cells` の **0始まりの添字** で返します。流出口や有効領域外への流下は `-1` です。Python では `-1` が末尾を指すため、参照前に除外してください。これは入力の D8 流向に基づく対応で、拡散波計算では他の隣接セルとの間にも流れが生じます。

## 初期化と継続を使い分ける

条件を変えて最初から計算するときは `model.start()` を呼びます。初期貯留量も計算し直します。以下の引数は任意で、省略した量には元の入力を使います。

| 引数 | 指定する値 |
| --- | --- |
| `slope_factor` | 元の斜面粗度に掛ける正のスカラー、または `model.slope_cells` と同じ順の1次元配列。既定は1 |
| `river_depth` | `model.river_depth` と同じ並びの初期河道水深（m）。例えば `model.river_depth * 0.9` |
| `rain` | `model.rain` と同じ形の雨量強度（m/s）。例えば `model.rain * 1.1` |
| `river_dt` | 河道の初回試行刻み（秒）。正の Python 整数。既定は入力ファイルの設定。適応刻みの規則は同じです |

水深と雨量強度は有限かつ非負とします。河道水深の配列は河道セル順、降雨の配列は（時刻, 有効セル順）です。セルは入力格子の上から下、各行の左から右に並びます。降雨は入力から有効セルに割り当てた後の値です。`model.rain_times`（秒）の先頭は時刻0で、`rain[0]` は積分に使いません。以降は各時刻で終わる区間の強度です。時刻と格子は固定です。

斜面計算では試行終了予定時刻の雨量強度を選び、再試行で刻みを縮めてもその強度を使います。降雨の切り替わりをまたぐ場合、区間内の強度を時間で加重平均した結果とは異なることがあります。[積分と勾配](model.md#積分と勾配)も参照してください。

途中から計算する場合は、同じ `model` の終端状態 `end` を使います。以下の操作はいずれも絶対時刻と降雨の参照位置を維持し、元の `end` は変えません。

| やりたいこと | 操作 | 水収支の扱い |
| --- | --- | --- |
| 計算を続ける | `model.run(end, stop)` | そのまま引き継ぐ |
| 助走後から条件を変えて比較する | `model.start_from(end, ...)` | 変更後の貯留を起点とし、累積降雨・流出・補正量をゼロに戻す |
| 途中の河道水深を補正する | `model.adjust_river_depth(end, river_depth=...)` | 累積降雨・流出を引き継ぎ、加えた水量を別に記録する |

### 同じ助走状態から二つの条件を試す

```python
# 全5ステップ以上のケースで最初の4ステップを共有
warm = model.run(model.start(), 4)
warm.check()
for factor in (0.9, 1.1):
    start = model.start_from(warm.end, slope_factor=factor)
    result = model.run(start, model.steps)
    result.check()
    print(factor, result.discharge[-1, 0])
```

`start_from` は斜面水深と累積浸透深を引き継ぎます。上表の `start` の引数を同じ形で指定でき、省略した量は助走終了時の値を使います。粗度倍率を指定すると、元の入力に対する倍率を置き換えます。最大水深や収支残差の最大値の集計も新しく始めます。過去の失敗は無効のままです。

### 観測時刻で水深を補正する

```python
depth = warm.end.river_depth
adjusted, delta = model.adjust_river_depth(warm.end, river_depth=depth * 1.05)
adjusted.check(delta)
forecast = model.run(adjusted, model.steps)
forecast.check()
print(delta, forecast.end.adjustment_volume)
```

`delta` は今回の補正で増減した水量、`adjustment_volume` は収支の起点からの合計です（m³、追加が正）。補正前までに出力した地点系列は変わりません。ステップ1以降に指定する河道水深は、流出口でゼロとします。水収支を確認するときは、起点の貯留量に補正量合計と累積降雨を加え、累積流出と現在の貯留量を引きます。補正量を降雨や流出に重ねて計上しないでください。

## 微分と失敗の確認

`prepare` は微分の外で済ませます。`start`、`start_from`、`adjust_river_depth`、`run` は目的関数の中で使えます。終了位置、`river_dt`、`adjoint` はコンパイル時に固定します。順計算と `jax.jvp` は既定の経路を、`jax.grad` や `jax.value_and_grad` は微分を通す各区間で `adjoint=True` を使います。`start_from` は勾配を遮断しません。助走を固定したい場合は微分の外で済ませてください。

```python
import jax
import jax.numpy as jnp

def loss(factor):
    result = model.run(model.start(slope_factor=factor), model.steps, adjoint=True)
    return jnp.mean((result.discharge[:, 0] / 0.1 - 1) ** 2), result

(value, result), grad = jax.value_and_grad(loss, has_aux=True)(1.0)
result.check(value, grad)
```

**最適化器に渡す前に、JAX の変換の外で必ず `check` を呼んでください。** 入力の形や区間の誤りは呼び出し時に拒否します。計算中の失敗では `end.ok` が偽になり、出力系列が NaN になります。失敗は次の区間にも残ります。`check` は内部試行の上限到達、最小刻みでの許容差超過、無効な入力や状態、非有限な出力・損失・勾配を `ArithmeticError` として報告します。失敗した試行は棄却してください。

`prepare(..., limit=...)` は内部試行回数の上限を指定します。既定は7000です。実行例の16や32はこの合成流域用です。逆モードの計算量は上限に依存します。出力には選択地点の全外部ステップの系列と終端状態を保持します。逆伝播には追加のメモリが必要です。

有限な勾配でも、乾湿境界や適応刻みの切り替わりで微小な入力変更への応答を表せない場合があります。`adjoint=True` は逆伝播のためにループの実行方法を変えます。どちらの経路でも、[刻み幅の変化を介した感度](verification/gradients.md#適応刻みを通じて生じる感度)が含まれ得ます。

推定を始める前に、実際に変えたい入力を正負に少しずつ動かし、同じ開始条件から毎回計算し直してください。複数の変化幅で、勾配から予測した変化と実際の変化を比較します。期間を延ばして急に差が広がる場合は、短い区間から順に、地点系列と引き継ぐ状態のどこで差が広がるかを確認します。[研究用 API の検証範囲](verification/research.md)と[モデルの積分方法](model.md#積分と勾配)も参照してください。
