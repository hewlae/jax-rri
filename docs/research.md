# 研究用 API で区間を進め、損失と感度を求める

開発版の `rri.research` は試験提供中です。RRI 形式のファイル出力を得るには[通常実行](../README.md)を使います。

## 合成流域で試す

リポジトリのルートで実行します。両例とも2行4列の流域で、外部刻みは5分です。目的関数と仮の観測値は利用者側の Python コードで定義します。

```sh
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --locked python examples/research_window.py
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --locked python examples/research_analysis.py
```

- [粗度・初期水深の感度と予報](../examples/research_window.py)は30分の助走を固定し、その後1時間の下流流量を目標値 0.1 m³/s と比較します。左側2列の斜面粗度を1.1倍、右側を0.9倍にした点で、二乗誤差の平均を両倍率で逆モード微分します。同じ粗度で予報を続け、開始95分後の河道水深を表示します。続く例では、冒頭20分間の水深と仮の観測値 0.1 m の二乗誤差を初期河道水深の一様倍率で順モード微分し、25分後の水深を予測します。
- [河道水深の補正と感度](../examples/research_analysis.py)は30分の助走後に水収支の集計を始め、45分の出力を得てから中流の水深を5%増やします。50、55、60分の下流流量を使った損失を補正倍率で順モード微分します。補正水量、流出口を除く面積加重平均河道水深、最後の5分間の平均流量も表示します。

流量偏差は 0.1 m³/s、水深偏差は 0.1 m で割ってから二乗します。表示する微分は指定した試行値での局所感度です。実際の同化では観測誤差、補正の制約や推定方法を目的に合わせて決めてください。

## 自分の流域を計算する

観測や係数の配列を作る前に、起動時に CPU と倍精度を選びます。`prepare` は JAX の設定を検査します。設定が合わないときは上の環境変数を指定してプロセスを起動し直してください。すでに単精度に丸めた値は、元のデータから作り直します。

```python
from rri.research import prepare

model = prepare("my-case/RRI_Input.txt", gauges=["downstream"])
inputs = model.default_inputs
window = model.run(model.start(), inputs, steps=model.steps)
window.check()
print(model.gauge_names, window.time_seconds, window.discharge[:, 0])
```

`prepare` は JAX 変換の外で一度呼びます。制御ファイル内の相対パスはそのファイルの位置から解決します。別のディレクトリも参照できるため、信頼できる入力を使ってください。

- `gauges` を省略すると地点ファイルの全地点を入力順に選びます。名前、名前の並び、または `{"middle": (2, 2), "downstream": (2, 3)}` のような辞書で指定できます。位置は合成例のものです。流出口を除く河道に置き、重複する名前や位置は避けてください。
- 地点系列を使わない場合は **`gauges=()`** を指定します。河道のない流域でも終端の斜面水深などを取得できます。
- `model.dt` は外部刻み（秒）、`model.steps` は全ステップ数です。完了済みのステップ数が `i` なら、`steps=k` で `[i, i+k)` を進めます。最初の出力は開始から `(i+1) * model.dt` 秒後、成功した終端の `window.end.step` は `i+k` です。旧開発版の絶対終点 `stop` を使っていた場合は `steps=stop - i` に換算し、次の区間で使う入力も渡してください。

### 地点系列と終端の格子量

`window.time_seconds` は各刻みの終端の経過秒です。`window.discharge` は直前の外部刻みの平均流量（m³/s）、`window.gauge_depth` は刻み終端の河床からの水深（m）です。形はともに `(k, 地点数)` で、列は `model.gauge_names` と `model.gauge_cells` の順です。地点なしでは `(k, 0)` になります。系列を間引いても平均流量の対象時間は変わりません。

`window.end` の `slope_depth`（斜面等価水深）、`river_depth`（河道水深）、`infiltrated`（累積浸透深）の単位は m です。斜面等価水深から地表の浸水深を求める際は、[モデルの物理過程](model.md)に合わせて変換してください。終端の斜面等価水深を地図に戻す例です。

```python
import jax.numpy as jnp

row, col = (model.slope_cells - 1).T
grid = jnp.full(model.grid_shape, jnp.nan).at[row, col].set(window.end.slope_depth)
```

`slope_cells`、`river_cells`、`gauge_cells` の位置は左上を (1, 1) とする（行, 列）です。`slope_outlet`、`river_outlet` は各配列順の流出口マスク、`river_storage_area` は有効河道面積（m²）です。`d8_downstream` は流下先の **0始まりの斜面セル添字** です。流出口や有効領域外を示す `-1` は参照前に除外します。拡散波では D8 流向以外の隣接セルにも流れが生じます。

## 助走を共有して入力を変える

全5ステップ以上の流域で最初の4ステップを共有し、残りの期間を二つの粗度で計算します。

```python
warm = model.run(model.start(), inputs, steps=4)
warm.check()
start = model.new_period(warm.end)
for factor in (0.9, 1.1):
    trial = inputs.replace(slope_n=inputs.slope_n * factor)
    result = model.run(start, trial, steps=model.steps - 4)
    result.check()
    print(factor, result.discharge[-1, 0])
```

**継続時にも毎回入力を渡します。** `replace` は指定した量を変更した新しい入力を返します。予測にも推定した係数を使う場合は、その係数を持つ `trial` を渡します。雨だけを改訂するなら `trial.replace(rain=forecast_rain)` とします。変更が効くのは次に進める区間からです。

有効斜面セル数を S、河道セル数を R、降雨時刻数を F とします。外部の配列は単位・時刻・セル順を合わせてください。値はすべて有限とします。

| 値 | 形と単位 | 指定方法 |
| --- | --- | --- |
| `inputs.slope_n` | (S,) s·m⁻¹ᐟ³ | `slope_cells` 順の正の Manning 粗度。倍率を使う場合はあらかじめ掛ける |
| `inputs.ksv` | (S,) m/s | 鉛直飽和透水係数。既定値が正のセルでは正、ゼロのセルではゼロ |
| `inputs.rain` | (F, S) m/s | 有効セルに割り当てた非負の全期間の雨量強度。将来分も検査する |
| `model.start(river_depth=h)` の `h` | (R,) m | `river_cells` 順の非負の初期河道水深。省略時は `model.initial_river_depth` |

`model.rain_times` は計算開始からの秒数です。先頭の時刻0の降雨は積分に使いません。以降は各時刻で終わる区間の強度です。斜面計算では試行終了予定時刻で雨を選び、再試行で刻みを縮めてもその強度を使います。降雨の切り替わりをまたぐ場合は[積分と勾配](model.md#積分と勾配)を参照してください。

## 水深の補正と水収支

```python
depth = warm.end.river_depth
adjusted, delta = model.adjust_river_depth(warm.end, river_depth=depth * 1.05)
adjusted.check(delta)
forecast = model.run(adjusted, inputs, steps=model.steps - 4)
forecast.check()
print(delta, forecast.end.adjustment_volume, forecast.balance.residual[-1])
```

`adjust_river_depth` は同時刻の河道水深を更新します。ステップ1以後は流出口をゼロに保ちます。`delta` は今回の補正水量、`adjustment_volume` は集計開始からの合計です（m³、追加が正）。補正までに得た地点系列はそのまま使えます。

`window.balance` の各項は外部刻みごとの体積（m³）です。`rain` と `outflow` は期間内の累積降雨・流出量です。`storage` は斜面貯留 `slope`、河道貯留 `river`、累積浸透量 `infiltration` の和です。`residual` は `storage_reference + rain − outflow − storage` で、終端の `storage_reference` には期首貯留と補正量合計が含まれます。

`model.new_period(state)` は絶対時刻・水深・累積浸透深を保ち、現貯留から水収支を集計し直します。補正後に呼ぶと補正分は期首貯留に入り、補正前に呼ぶと新期間の補正量に入ります。

## 微分と成否の確認

`jax.jvp` と順計算には既定設定を使います。`jax.value_and_grad` などで逆伝播を通す各区間には `model.with_settings(enable_reverse=True)` を使います。設定を変えたモデルは準備時の入力と状態を共有できます。別に `prepare` したモデルの状態や入力は渡せません。

逆モードで `lax.while_loop` に関するエラーが出た場合は、勾配を通す助走区間も含めて `enable_reverse=True` を指定したモデルで計算してください。既定のループはステップごとに試行回数が変わります。逆モード用のループでは、所定の上限までの反復のうち必要な試行で状態を更新します。

- `steps` は出力長を決める正の Python 整数です。`model.settings.river_dt` は河道の初回試行刻み（秒）、`limit` は内部試行回数の上限です。`with_settings` は指定した項目だけを変更したモデルを返します。これらの設定と区間長はコンパイル時に固定します。逆モードの計算量は上限に依存します。例の32は合成流域用です。
- `new_period` は勾配を通します。助走を固定する場合は目的関数の外で計算します。助走中の入力に対する感度も必要なら、助走を目的関数に含めます。
- **最適化器に渡す前に JAX 変換の外で `window.check(loss, grad)` を呼びます。** 損失と一緒に `window.status` だけを返す場合は `status.check(loss, grad)` とします。成否と、引数に渡した値の有限性を確認できます。
- 入力の形や設定の誤りは呼び出し時に例外になります。時刻範囲の超過、不正な入力値、試行上限到達、最小刻みでの許容差超過などでは `window.status.ok` が偽になり、`check` が `ArithmeticError` を送出します。失敗した区間の時刻は −1、出力系列は NaN です。終端に失敗が残るので、再試行には直前の成功した状態を使います。
- `jax.vmap` 後の `status.ok` は候補ごとの真偽値です。`check` は1件でも失敗すると例外を送出します。失敗を含むバッチで損失や勾配を集約した場合は、その評価を棄却し、有効な入力で計算し直します。

乾湿境界や適応刻みの切り替わりでは感度が急変し得ます。入力を正負に少しずつ動かし、複数の変化幅で微分から予測した変化と再計算の結果を比べてください。[研究用 API の検証範囲](verification/research.md)と[刻み幅の変化を介した感度](verification/gradients.md#適応刻みを通じて生じる感度)も参照してください。
