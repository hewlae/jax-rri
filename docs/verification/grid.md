# 格子初期化と河道流出口

[局所比較の準備](../reproduction.md#原版と同じ内部状態から計算する)に加え、公式の `rectangle` 入力を用意し、`uv run --locked rri-verify local grid` を実行します。実行先で入力の複製から試験条件を作成します。

## G02 格子初期化

平面直角座標の湿潤状態、緯度経度の湿潤・乾燥状態の3条件で、初回の水深から体積への変換までを調べます。標高の下限で無効となるセル、集水面積の閾値付近、斜めの河道、明示した流出口と流下先の条件により流出口となる2セルを含みます。

セルの順序、添字、流下先、フラグは完全一致、読み込んだ斜面・河道水深と浸透状態はビット一致を求めます。幾何、総貯留量、変換後の体積の許容差は相対 2e-12、絶対 1e-12 です。川幅は流下元となるセルでは計算に使う辺の値を読み、辺を持たない流出口では初期化と同じ関数で再計算します。幾何をそろえた場合の差も演算順序の影響を調べるために記録します。

## R03 河道流出口

流出口の3条件（明示指定、格子外への流下、無効セルへの流下）と拡散波・運動波を組み合わせた6条件です。降雨ゼロで2秒の外部ステップを1回進め、河道の2試行を調べます。流下先から流出口と判定されたセルについて、拡散波の逆流と運動波で同じセルを流下先とする場合の出力流量（セル間の正味の移動量はゼロ）を含みます。

初期化、試行列、各段の体積と流量、移動体積、出力流量、排水体積、終端状態を照合します。実装間の絶対許容差は各量の単位（水深 m、体積 m³、流量 m³/s）で 1e-10 です。JAX 内で記録した各段の流量と再計算値の絶対許容差は 1e-12 m³/s です。記録の有無による JAX の出力と、途中経過を記録した原版と終端だけを記録した原版の再開用状態が、それぞれビット単位で一致することも確認します。長期間の累積誤差は対象外です。

## 河道幾何の回帰試験

`uv run --locked pytest -q tests/physics/test_local_river_geometry.py` で実行できます。自作の2行4列の格子を通常の入力形式で読み込みます。原版や公式入力は不要です。上記の `local grid` とは入力と判定基準が異なります。

- **低緯度と中緯度**。河道の接続先は完全一致を求めます。格子幅、セル面積、流下する4辺の川幅と距離、5河道セルの河岸高・河床高・面積比を原版の初期化時の値と照合します。体積は原版の面積と面積比から再構成します。数学関数や積の丸めで末尾の数ビットがずれる余地を取り、これらの正の倍精度値の差を4 ULP（表現可能な数で4段階）以内とします。この幅は短い幾何計算にだけ適用します。
- **平面直角座標**。一辺10 mの格子、幅2 m、区間長10 m、水深3 mなら貯留量は60 m³です。斜めの辺の距離は10√2 mですが、貯留に使う区間長は変わりません。
- **貯留量換算**。入力から作る `CuiGraph` は川幅と区間長の積を保持し、面積比を介して実効貯留面積を求めます。直接構築した `Graph` は与えられた面積をそのまま使います。この違いが JIT コンパイル後も保たれることと、水深1 mで河道面積を変えたときの体積の方向微分が各セルで1 mになることを確認します。時間積分を含む勾配は対象外です。

### 経緯度の参照値を取り直す場合

原 RRI モデルプログラムの著作権は土木研究所（ICHARM）にあります。参照値は計測処理を加えた改変版 RRI-CUI 1.4.2.7 の計算結果です（Linux amd64、ifx 2025.3.2、`-O3 -qopenmp`、OpenMP 1スレッド）。公表・頒布時は原著作権と改変版による結果である旨の両方を表示してください。[利用条件](../distribution.md)

[局所比較](../reproduction.md#原版と同じ内部状態から計算する)の `local basin` でビルドした `basin-probe` を使います。通常の `local basin` は Solo30s 用です。次のコマンドで小格子用の作業先を新規作成し、計測版に渡す乾燥初期状態を用意します。

```sh
uv run --locked python - <<'PY'
import os
from pathlib import Path
from struct import pack
from tempfile import mkdtemp

import numpy as np
from tests.physics.test_local_river_geometry import EQUATORIAL_GRID, MIDLATITUDE_GRID, _load_grid_case

root = Path(mkdtemp(dir=os.environ["RRI_DATA_ROOT"], prefix="geometry-"))
print(root)
for name, origin, size, grids in [
    ("equatorial", (27.123, -0.75), 0.0037, EQUATORIAL_GRID),
    ("midlatitude", (-103.21, 45.37), 0.0083, MIDLATITUDE_GRID),
]:
    case = root / name
    case.mkdir()
    graph, _ = _load_grid_case(case, origin, size, grids)
    cells = np.indices((2, 4)).reshape(2, -1).T + 1
    with (case / "river-start.bin").open("xb") as f:
        f.write(pack("<6id", 4, 2, 5, 8, 0, 1, 30.0))
        for i, j in cells[graph.river_cell]:
            f.write(pack("<iid", i, j, 0.0))
        for i, j in cells:
            f.write(pack("<iidd", i, j, 0.0, 0.0))
PY
```

同じ Intel Fortran 環境で、生成した各ディレクトリを作業ディレクトリにして `/path/to/basin-probe record` を実行します。初回の河道計算前に書かれる `river-geometry.bin` の並びは [read_geometry](../../rri/verification/local/basin_comparison.py) を参照してください。面積比はストリームの `ratio` です。川幅と距離は最後の流出口を除く4辺を使用します。初期化以降の流量はこの参照値に含めません。
