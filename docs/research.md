# 研究用 API で地点系列と勾配を求める

開発版の `rri.research` から、流量や河道水深を使う目的関数を Python で定義できます。API は試験提供中です。v0.3.0 には含まれません。RRI 形式のファイル出力を得たい場合は[通常実行](../README.md)を使ってください。

## 合成流域で試す

リポジトリのルートで実行します。原版、外部データ、Docker は不要です。

```sh
uv run --locked python examples/research_window.py
```

[実行例](../examples/research_window.py)は8セルの流域で下流1地点を選び、次の二つの損失と微分を表示します。

1. 2時間の流量を 0.1 m³/s で割り、1からの偏差の二乗を平均します。斜面粗度の一様倍率で逆モード微分します。
2. 冒頭20分の河道水深に対して 0.1 m を使って同様に損失を作り、初期河道水深の一様倍率で順モード微分します。その終端状態から計算を続け、開始25分後の水深を表示します。

どちらも倍率1での感度です。目標値は例示用で、推定や観測の同化は行いません。

## 自分の入力を使う

観測点出力を有効にし、流出口以外の河道セルに観測点を置きます。観測点名は入力の地点ファイルに合わせます。公式例の `rectangle` は河道がないので、この例には使えません。

```python
from rri.research import prepare

model = prepare("my-case/RRI_Input.txt", gauges=["downstream"])
window = model.run(model.start(), model.steps)
window.check()
print(model.gauge_names, window.time_seconds, window.discharge[:, 0])
```

`prepare` は入力を一度読み、計算に使用する JAX の設定をプロセス全体で CPU・倍精度にします。JAX の初期化や配列作成の前に呼んでください。相対パスは通常実行と同様に制御ファイルの位置を基準に解決します。参照先はその外にも置けるため、信頼できる入力を使ってください。RRI の出力ファイルは書きません。

- `gauges` は地点名または地点名の並びです。省略時は全地点を入力順に選びます。空の選択、重複、特定できない地点、河道以外の点と流出口は拒否します。
- `model.dt` は外部刻み（秒）、`model.steps` は全ステップ数です。`model.run(start, stop)` は開始位置を含み、終了位置を含まない範囲を進めます。`stop` は計算開始からの累積ステップ数です。
- `window.discharge` は直前の外部刻みの平均流量（m³/s）、`window.stage` は刻み終端の河床からの水深（m）です。どちらも形状は（ステップ数, 選択地点数）です。`window.time_seconds` は終端の経過秒です。時系列を間引いても流量の平均区間は変わりません。
- `window.storage` は各時刻の流域全体の累積降雨、累積流出、貯留量、収支残差、斜面貯留、河道貯留、累積浸透の順です（m³）。

## 初期化と継続を使い分ける

条件を変えて最初から計算するときは `model.start()` を呼びます。初期貯留量も計算し直します。以下の引数は任意で、省略した量には元の入力を使います。

| 引数 | 指定する値 |
| --- | --- |
| `slope_factor` | 全斜面の粗度に掛ける正のスカラー。既定は1 |
| `river_depth` | `model.river_depth` と同じ並びの初期河道水深（m）。例えば `model.river_depth * 0.9` |
| `rain` | `model.rain` と同じ形の雨量強度（m/s）。例えば `model.rain * 1.1` |

水深と雨量強度は有限かつ非負とします。河道水深の配列は河道セル順、降雨の配列は（時刻, 有効セル順）です。セルは入力格子の上から下、各行の左から右に並びます。降雨は入力から有効セルに割り当てた後の値です。`model.rain_times`（秒）の先頭は時刻0で、`rain[0]` は積分に使いません。以降は各時刻で終わる区間の強度です。時刻と格子は固定です。

途中から続けるときは、同じ `model` に前の区間の `end` を渡します。状態、粗度と降雨、次のステップ番号、収支の基準が引き継がれます。

```python
# 全5ステップ以上のケースで、最初の4ステップと残りに分割
first = model.run(model.start(river_depth=model.river_depth * 0.9), 4)
first.check()
rest = model.run(first.end, model.steps)
rest.check()
```

## 微分と失敗の確認

`prepare` は微分の外で済ませます。`start` と `run` は目的関数の中で使えます。終了位置と `adjoint` はコンパイル時に決まる Python の整数と真偽値にします。順計算と `jax.jvp` は既定の経路を、`jax.grad` や `jax.value_and_grad` は各区間で `adjoint=True` を使います。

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

`prepare(..., limit=...)` は内部試行回数の上限を指定します。既定は7000です。例の16はこの合成流域用です。逆モードの計算量は上限に依存します。出力には選択地点の全外部ステップの系列と終端状態を保持します。逆伝播には追加のメモリが必要です。

有限な勾配でも、乾湿境界や適応刻みの切り替わりで微小な入力変更への応答を表せない場合があります。`adjoint=True` は逆伝播のためにループの実行方法を変えます。どちらの経路でも、[刻み幅の変化を介した感度](verification/gradients.md#適応刻みを通じて生じる感度)が含まれ得ます。

推定を始める前に、実際に変えたい入力を正負に少しずつ動かし、同じ開始条件から毎回計算し直してください。複数の変化幅で、勾配から予測した変化と実際の変化を比較します。期間を延ばして急に差が広がる場合は、短い区間から順に、地点系列と引き継ぐ状態のどこで差が広がるかを確認します。[研究用 API の検証範囲](verification/research.md)と[モデルの積分方法](model.md#積分と勾配)も参照してください。
