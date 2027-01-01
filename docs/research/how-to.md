# 研究用 API の使い方

[最初の計算](../research.md) · [API リファレンス](reference.md) · [検証範囲](../verification/research.md)

- [自分の流域と地点を選ぶ](#自分の流域と地点を選ぶ)
- [助走を共有して粗度を変える](#助走を共有して粗度を変える)
- [終端の水深を格子に戻す](#終端の水深を格子に戻す)
- [途中で河道水深を補正する](#途中で河道水深を補正する)
- [損失を粗度倍率で微分する](#損失を粗度倍率で微分する)
- [複数の候補をまとめて試す](#複数の候補をまとめて試す)
- [内部試行回数を調べる](#内部試行回数を調べる)
- [計算が失敗したとき](#計算が失敗したとき)

## 自分の流域と地点を選ぶ

以下の共通部分と、試したい節のコードを一つの Python ファイルに保存します。[準備](../research.md#準備)の後、`JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --locked python trial.py` のように実行します。例では外部ステップが6回以上あり、`downstream` という河道上の地点が登録された入力を使います。パスと地点名を自分のものに置き換えてください。

```python
import jax
import jax.numpy as jnp

from rri.research import prepare

model = prepare("my-case/RRI_Input.txt", gauges="downstream")
inputs = model.default_inputs
```

`prepare` は JAX 変換の外で一度呼びます。制御ファイル内の相対パスはそのファイルの親ディレクトリから解決します。親の外も参照できるため、信頼できる入力を使ってください。

- 登録済みの全地点を使うには `gauges` を省略します。名前の並びを渡せば列順を指定できます。結果の列は `model.gauge_names` 順です。
- 位置を直接指定する場合は `gauges={"site": (2, 3)}` のように、左上を (1, 1) とする（行, 列）で選びます。流出口を除く河道を指定します。
- 地点系列が必要ない場合や河道がない場合は `gauges=()` を指定します。地点系列の列数は0になります。下の格子への変換はこの場合も使えます。

## 助走を共有して粗度を変える

先頭4ステップは共通の入力で計算し、その後の2ステップを異なる粗度で予測します。

```python
warm = model.run(model.start(), inputs, steps=4)
warm.check()
start = model.new_period(warm.end)
for factor in (0.9, 1.1):
    trial = inputs.replace(slope_n=inputs.slope_n * factor)
    forecast = model.run(start, trial, steps=2)
    forecast.check()
    print(factor, forecast.time_seconds.tolist(), forecast.discharge[:, 0])
```

`steps` は今回進めるステップ数です。`new_period` は助走後の時刻・水深・累積浸透深を保ち、そこから水収支を集計し直します。集計も継続するなら `warm.end` を直接使います。

**区間ごとに入力を渡します。** 続く予測でも同じ倍率を使う場合は `trial` を渡します。降雨だけを差し替える場合は `trial.replace(rain=forecast_rain)` とします。降雨強度は m/s で、[全期間の配列](reference.md#inputs)を渡します。未使用の行も検査されます。変更が計算に効くのは、次に進める区間からです。

## 終端の水深を格子に戻す

`slope_cells` の位置から1を引くと Python の配列添字になります。有効斜面セル以外は NaN のまま残します。

```python
window = model.run(model.start(), inputs, steps=4)
window.check()
row, col = (model.slope_cells - 1).T
grid = jnp.full(model.grid_shape, jnp.nan).at[row, col].set(window.end.slope_depth)
print(grid.shape)
```

この格子の値は[斜面の等価水深](../model.md#対応する物理過程)（m）です。土壌層内の水を含む場合は、地表の浸水深と区別してください。`d8_downstream` は0始まりの斜面セル添字で、接続先のない −1 は参照前に除外します。拡散波では D8 流向以外の隣接セルにも流れが生じます。

## 途中で河道水深を補正する

4ステップ後に流出口以外の河道水深を5%増やします。`river_depth` に渡すのは補正後の全河道の水深（m）です。ステップ1以降は流出口をゼロに保ちます。

```python
before = model.run(model.start(), inputs, steps=4)
before.check()
depth = jnp.where(model.river_outlet, 0.0, before.end.river_depth * 1.05)
adjusted, delta = model.adjust_river_depth(before.end, river_depth=depth)
adjusted.check(delta)
after = model.run(adjusted, inputs, steps=2)
after.check()
print(delta, after.end.adjustment_volume, after.balance.residual[-1])
```

補正では時刻を進めません。補正前の地点系列は変わらず、次の区間に補正が反映されます。表示する値は今回の補正水量、集計開始からの補正水量の合計、最後の水収支残差です（m³、補正は追加が正）。

補正分を新期間の期首貯留に含めるには補正の**後**に `new_period` を呼びます。新期間の補正量として数えるには補正の**前**に呼びます。[水収支の各項](reference.md#balance)・[中流だけを補正して感度を求める例](../../examples/research_analysis.py)

## 損失を粗度倍率で微分する

逆モードで微分する区間には `enable_reverse=True` を指定します。通常は試行回数を測るための予備実行や `limit` の変更は不要です。[合成例](../../examples/research_window.py)でも既定の上限を使います。

最初の4ステップそれぞれの平均流量を、仮の目標 0.1 m³/s と比べます。目標との差を 0.1 m³/s で割り、二乗して時間平均した値を損失とします。すべての斜面セルに共通の粗度倍率を1とした点で微分します。

```python
reverse = model.with_settings(enable_reverse=True)
start = model.start()

def loss(factor):
    trial = inputs.replace(slope_n=inputs.slope_n * factor)
    result = reverse.run(start, trial, steps=4)
    error = (result.discharge[:, 0] - 0.1) / 0.1
    return jnp.mean(error**2), result.status

evaluate = jax.jit(jax.value_and_grad(loss, has_aux=True))
(value, status), derivative = evaluate(1.0)
status.check(value, derivative)
print(value, derivative)
```

- `has_aux=True` で成否を損失と一緒に返し、JAX 変換の外で `check` を呼びます。これで計算の成功と渡した値の有限性を確認できます。
- 順モードの `jax.jvp` や順計算では既定設定を使えます。
- 助走を固定するなら目的関数の外で計算します。助走中の入力に対する感度も含めるなら、助走も目的関数の中で計算します。`new_period` は微分を通します。
- 計算を `jax.jit` でまとめる範囲によって[丸めの影響が変わることがあります](https://docs.jax.dev/en/latest/faq.html#jit-changes-the-exact-numerics-of-outputs)。検算には実際の推定と同じ関数・設定を使い、順計算の値と微分をそれぞれ照合します。
- 有限な微分値でも、乾湿や[適応刻みの切り替わり](../verification/gradients.md#適応刻みを通じて生じる感度)の近くでは、入力を実際に変えたときの損失変化と合わないことがあります。正負の複数の変化幅で、微分から予測した変化と再計算した変化を比べてください。

## 複数の候補をまとめて試す

`jax.vmap` で候補ごとに独立に計算します。失敗時の表示を確かめるため、粗度がゼロになる候補を1件含めます。

```python
def predict(factor):
    trial = inputs.replace(slope_n=inputs.slope_n * factor)
    result = model.run(model.start(), trial, steps=4)
    return result.status, result.discharge[-1, 0]

status, discharge = jax.vmap(predict)(jnp.array([0.9, 0.0, 1.1]))
print(status.ok.tolist())
print(discharge[status.ok])
```

前後の2件が成功した場合、成否は `[True, False, True]` です。バッチ全体の `status.check()` は1件でも失敗すれば例外を送出します。失敗を含む候補の損失や勾配をすでに集約した場合は、その評価を棄却して有効な入力だけで計算し直します。

## 内部試行回数を調べる

試行上限のエラーを調べるときは、短い区間など、**成功した計算**の終端で試行回数を確認できます。逆モードでも同じ情報を取得できます。

```python
window = model.run(model.start(), inputs, steps=4)
window.check()
print(int(window.end.max_river_attempts), int(window.end.max_slope_attempts))
```

- 各値は集計期間中の外部1ステップに要した試行回数の最大値です。棄却も数えます。助走を除く場合は、助走の終端で `model.new_period` を呼びます。水収支の集計も同時に始め直します。
- 既定の `limit=7000` は河道・斜面にそれぞれ適用されます。入力や計算区間を変えると必要な試行回数も変わるので、直前の最大値まで上限を下げると次の計算で失敗することがあります。
- 上限不足で失敗したら、失敗理由と入力を確認し、必要に応じて `model.with_settings(limit=n)` に現在の上限より大きな Python 整数を渡します。直前に成功した状態から再実行し、結果を `check` してください。[逆モードの処理と計測例](../verification/research.md#逆モードと試行上限)

## 計算が失敗したとき

| 症状 | 確認すること |
| --- | --- |
| `prepare` で CPU・float64 の `RuntimeError` | 環境変数を指定して Python を起動し直し、丸め済みの配列は元のデータから作り直す |
| `ValueError` やトレース時のエラー | [形・セル順・単位](reference.md#inputs)を確認。入力と状態は同じ `prepare` に由来するものを使い、`steps` は正の Python 整数に固定する |
| 逆モードで `lax.while_loop` のエラー | 助走を含め、逆伝播する全区間で `enable_reverse=True` を指定する |
| `check` で `ArithmeticError` | [失敗理由](reference.md#status)と候補の位置を読み、入力値・残りステップ数・試行上限・最小刻みでの許容差超過を切り分ける。損失・微分も有限か確認する |

失敗した区間の系列は無効です。終端の状態にも失敗が残ります。再試行には、直前に成功した状態を使ってください。

原 RRI モデルプログラムの著作権は土木研究所（ICHARM）にあります。上記の計算は改変版 JAX-RRI によるものです。[利用条件](../distribution.md)
