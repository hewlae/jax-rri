# 研究用 API で最初の区間を計算する

`rri.research` は、流域計算の途中で条件を変えたり、流量から作った損失を JAX で微分したりするための Python API です。v0.4.0 から試験提供しています。RRI 形式のファイルを出力する場合は[通常実行](../README.md)を使います。

[自分の流域で使う・目的別の手順](research/how-to.md) · [API リファレンス](research/reference.md) · [設計方針](design/research-api-direction.md) · [検証範囲](verification/research.md)

## 準備

Python 3.12 と [uv](https://docs.astral.sh/uv/) を用意し、取得したソースのルートで実行します。以下の例はすべて2行4列の合成流域を使います。原版 RRI、外部データ、Docker は不要です。

```sh
uv sync --locked
```

Python 起動時に CPU と倍精度を指定します。`prepare` は設定を検査し、呼び出し元の設定を変更しません。

## 20分の流量を取り出し、さらに5分進める

次のコードを `first_run.py` に保存します。`write_coupled_basin` はこの例の入力を作るテスト用の関数です。実際の流域では `prepare` に手元の `RRI_Input.txt` のパスを渡します。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from rri.research import prepare
from rri.verification.cases.synthetic import write_coupled_basin

with TemporaryDirectory() as directory:
    source = write_coupled_basin(Path(directory))
    model = prepare(source, gauges="downstream")

inputs = model.default_inputs
window = model.run(model.start(), inputs, steps=4)
window.check()
print(model.gauge_names, window.time_seconds.tolist(), window.discharge.shape)

forecast = model.run(window.end, inputs, steps=1)
forecast.check()
print(forecast.time_seconds.tolist())
```

```sh
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --locked python first_run.py
```

次の2行が表示されます。

```text
('downstream',) [300, 600, 900, 1200] (4, 1)
[1500]
```

1. `prepare` が流域と観測地点を読み込み、`model.start()` が時刻0の状態を作ります。外部刻みはこの例では300秒です。
2. `steps=4` で4ステップ進め、`window.check()` で成否を確認します。出力は4時刻・1地点です。最後の `window.discharge[-1, 0]` は15〜20分の**平均流量**（m³/s）、`window.gauge_depth[-1, 0]` は20分時点の**河道水深**（m）です。
3. `window.end` を開始状態として、同じ `inputs` でもう1ステップ進めます。時計は続くため、次の出力は25分時点になります。入力は区間ごとに指定できます。

## 損失を微分する

同梱のプログラムでは、観測に見立てた値と計算値の差から損失を作ります。どちらも Python の起動時に上と同じ設定を指定します。

```sh
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --locked python examples/research_window.py
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --locked python examples/research_analysis.py
```

| 例 | 微分する量 | 何を変えるか |
| --- | --- | --- |
| [粗度を変えて予測](../examples/research_window.py) | 30分の助走後、1時間の下流流量から作る損失 | 流域の左側と右側の斜面粗度倍率。助走を固定した逆モード微分 |
| [初期水深を変えて予測](../examples/research_window.py) | 最初の20分の下流水深から作る損失 | 初期河道水深の一様倍率。順モード微分 |
| [途中で水深を補正](../examples/research_analysis.py) | 45分時点で補正した後、15分間の下流流量から作る損失 | 中流の河道水深の補正倍率。順モード微分 |

流量の偏差は 0.1 m³/s、水深の偏差は 0.1 m で割ってから二乗し、時間平均しています。表示する微分は、指定した入力の近くで損失がどう変化するかを表します。[微分結果を使う前の確認](research/how-to.md#損失を粗度倍率で微分する)も参照してください。

原 RRI モデルプログラムの著作権は土木研究所（ICHARM）にあります。実行例の計算結果は改変版 JAX-RRI によるものです。結果の公表・頒布時には[利用条件](distribution.md)を確認してください。
