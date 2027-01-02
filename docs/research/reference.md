# 研究用 API リファレンス

試験提供中の `rri.research` の公開名を示します。モデルは `prepare` から、入力と状態はそのモデルから取得します。内部属性や各型のコンストラクターは利用者向けの仕様に含みません。

[クイックスタート](../research.md) · [操作手順](how-to.md) · [設計方針](../design/research-api-direction.md) · [検証範囲](../verification/research.md)

- [prepare](#prepare) で流域と地点を選び、[Model](#model) で初期化・区間計算・補正・集計期間の変更を行います。
- [RunSettings](#runsettings) は積分設定、[Inputs](#inputs) は物理入力、[State](#state) は時刻境界の状態です。
- [Window](#window) は区間の出力、[Balance](#balance) は水収支、[Status](#status) は成否と検査方法を示します。

Python からは `help(prepare)`、`help(model.run)` などで個々の操作を調べられます。

表の形は候補1件分です。S は有効斜面セル数、R は河道セル数、G は選択地点数、F は降雨時刻数、k は今回進める外部ステップ数です。`()` はスカラーを表します。水深や物理入力には指定の形の実数配列を渡します。整数・浮動小数点の値は float64 に変換されます。スカラーの自動展開はありません。

## prepare

`prepare(source, *, gauges=None, limit=7000) -> Model`

JAX 変換の外で呼びます。Python 起動時に `JAX_PLATFORMS=cpu JAX_ENABLE_X64=1` を指定します。既定バックエンドが CPU でない場合や倍精度が無効の場合は `RuntimeError` になります。

- `source` は制御ファイルのパス、または読み込み済みの `Case` です。ファイル内の相対パスは制御ファイルの親ディレクトリを基準とし、その外も参照できるため、信頼できるファイルを使います。`Case` は複製し、計算期間、係数、初期値、降雨の形や値を検査します。
- `gauges` は下表の指定順で出力列を決めます。空白だけの名前、名前や位置の重複、曖昧な名前、河道外や流出口の位置は `ValueError` になります。
- `limit` は [RunSettings](#runsettings) の試行回数上限です。ファイルの読み込みや入力の検証に失敗すると準備時に例外が発生します。

| gauges の指定 | 選択 |
| --- | --- |
| `None` | 入力の全地点を登録順に選択。登録が空ならエラー |
| 文字列または名前の並び | 登録済みの1地点または複数地点 |
| 名前から位置へのマッピング | 例は `{"site": (2, 3)}`。整数の（行, 列）で新規地点を指定可能。既存名は登録位置と一致させる |
| `()` | 地点なし。河道なしでも使用可能。空リストや空辞書はエラー |

## Model

`prepare` の戻り値です。格子位置は左上を (1, 1) とし、行は下向き、列は右向きに増えます。配列のセル順は対応する位置表に従います。

| 属性 | 形・型 | 内容 |
| --- | --- | --- |
| `steps` | int | 全期間の外部ステップ数 |
| `dt` | int | 外部刻み（秒） |
| `settings` | RunSettings | 現在の積分設定 |
| `default_inputs` | Inputs | 準備時の物理入力 |
| `initial_river_depth` | (R,) | 既定の初期河道水深（m） |
| `rain_times` | (F,) | 開始からの秒。0から狭義単調増加し、最終時刻は全期間を覆う |
| `grid_shape` | 整数の組 | 格子全体の（行数, 列数） |
| `slope_cells` | (S, 2) | 有効斜面セルの（行, 列） |
| `slope_outlet` | (S,) | 斜面の流出口で真 |
| `d8_downstream` | (S,) | D8 流下先の0始まりの斜面添字。流出口や接続先なしは −1。流向情報を持たない場合は取得時に ValueError |
| `river_cells` | (R, 2) | 流出口を含む河道セルの（行, 列） |
| `river_outlet` | (R,) | 河道の流出口で真 |
| `river_storage_area` | (R,) | 河道水深を体積に換算する有効面積（m²） |
| `gauge_names` | 長さ G の文字列タプル | 地点系列の列名 |
| `gauge_cells` | (G, 2) | 各列に対応する（行, 列） |

格子配列の添字には位置表から1を引いた値を使います。`d8_downstream` の −1 は参照前に除外します。

### Model.start

`model.start(*, river_depth=None) -> State`

ステップ0で初期化し、初期貯留を水収支の基準にします。`river_depth` は河道順の有限・非負の水深 (R,)（m）です。省略時は `model.initial_river_depth` を使います。値が不正なら既定水深で失敗状態を返します。

### Model.run

`model.run(state, inputs, *, steps) -> Window`

開始状態 `state` の完了数を i とすると、`steps=k` で外部ステップ [i, i+k) を進めます。成功時は `window.end.step` が i+k になります。次の区間にはこの終端と、その区間で使う `inputs` を毎回渡します。

- k は 1 以上 `model.steps` 以下の Python の int です。範囲外や型違いは `ValueError`、i+k が全期間を超える場合は失敗した [Window](#window) を返します。
- `state` と `inputs` は同じ `prepare` 呼び出しに由来するものを使います。別に準備したモデルの値を渡すと `ValueError` になります。状態を受け取る他のメソッドも同じ制約を持ちます。
- `jax.jit` などではモデルを関数の外で準備し、設定と k を静的に固定します。`jax.vmap` で複数候補を扱うときは、各呼び出しに1候補分の状態と入力を渡します。

### Model.new_period

`model.new_period(state) -> State`

現在の貯留を期首貯留とし、累積降雨量・流出量・補正量をゼロに戻します。成功時は河道・斜面の最大試行回数もゼロに戻します。経過ステップ、降雨の時計、水深、累積浸透深、失敗情報を引き継ぎます。微分もこの境界を通ります。

### Model.adjust_river_depth

`model.adjust_river_depth(state, *, river_depth) -> tuple[State, jax.Array]`

同時刻の更新後の状態と、今回の河道貯留の増減量（スカラー、m³、追加が正）を返します。`river_depth` は更新後の全河道水深 (R,)（m）で、有限・非負とし、ステップ1以降は流出口を0にします。補正量を基準貯留と累積補正量に加えます。補正前の地点系列は更新されません。失敗時は補正量が NaN になります。

矩形河道では各セルの補正後と補正前の水深差を体積に換算して合計します。微小な補正量は、大きな基準貯留に加算するときや複数地点の増減を合計するときに丸めの影響を受けます。今回の補正量を調べるには返り値の第2要素を使います。

### Model.with_settings

`model.with_settings(**changes) -> Model`

[RunSettings](#runsettings) の指定項目だけを変更したモデルを返します。元のモデルと入力・状態を共有できます。未知の設定名は `TypeError` になります。

## RunSettings

`model.settings` から参照します。値の型や範囲が不正なら `ValueError` になります。

| 属性 | 型・初期値 | 意味 |
| --- | --- | --- |
| `river_dt` | 正の Python int、流域の設定値 | 河道の初回試行刻み（秒）。外部刻みを超える値を指定すると、計算時に外部刻みに制限される |
| `limit` | 正の Python int、既定 7000 | 外部ステップごとに河道・斜面それぞれに適用する試行回数上限。棄却も数える |
| `enable_reverse` | Python bool、既定 False | True で逆モード微分に対応。積分完了後の反復をブロック単位で省く |

順計算と順モード微分には既定設定を使えます。逆モード微分を通す各区間では `model.with_settings(enable_reverse=True)` を使います。通常は試行上限を変更する必要はありません。上限までに積分を完了できなければ失敗します。ちょうど最後の試行で完了した場合、上限超過にはなりません。[試行回数の確認](how-to.md#内部試行回数を調べる)・[逆モードと試行上限](../verification/research.md#逆モードと試行上限)

## Inputs

`model.default_inputs` または `Inputs.replace` の戻り値です。各値は有限とし、斜面順に並べます。

| 属性 | 形・単位 | 制約 |
| --- | --- | --- |
| `slope_n` | (S,) s·m⁻¹ᐟ³ | 斜面の Manning 粗度係数。正 |
| `ksv` | (S,) m/s | 鉛直飽和透水係数。既定値が正のセルでは正、ゼロのセルではゼロ |
| `rain` | (F, S) m/s | 全期間の非負の降雨強度。行は `model.rain_times` 順 |

時刻0の行も検査対象です。積分には2行目以降を使い、各行は直前の降雨時刻からその行の時刻までの強度を表します。斜面の内部刻みでは試行終了予定時刻で降雨を選び、刻みを短縮して再試行しても選択を維持します。

### Inputs.replace

`inputs.replace(**changes) -> Inputs`

表の属性をキーワードで指定し、新しい入力を返します。例えば `inputs.replace(slope_n=inputs.slope_n * factor)` で倍率を反映します。未知の名前や形の違い、実数以外の配列は `ValueError`、配列に変換できない型は `TypeError` などになります。値域と有限性は `run` が全配列について判定します。

## State

`model.start()`、区間終端、補正後または集計再開時に得る境界状態です。水深の指定時も形や実数型の誤りは呼び出し時に例外になります。

| 属性 | 形・型 | 意味 |
| --- | --- | --- |
| `step` | () int32 | 完了済みの外部ステップ数。経過秒はこの値と `model.dt` の積 |
| `status` | Status | この境界までの成否 |
| `river_depth` | (R,) | 河床からの河道水深（m） |
| `slope_depth` | (S,) | 斜面の等価水深（m）。地表浸水深への換算は[物理過程](../model.md)を参照 |
| `infiltrated` | (S,) | 累積浸透深（m） |
| `adjustment_volume` | () | 集計開始以降の符号付き補正水量の合計（m³） |
| `storage_reference` | () | 期首貯留に補正水量の合計を加えた値（m³） |
| `max_river_attempts` | () int32 | 集計期間中の外部1ステップあたりの河道の最大試行回数。河道がなければ0 |
| `max_slope_attempts` | () int32 | 同じ期間の外部1ステップあたりの斜面の最大試行回数 |

試行回数には棄却した試行も含みます。初期化と `new_period` の直後は両方とも0です。区間を継続したり水深を補正したりしても、それまでの最大値を引き継ぎます。失敗した区間の終端には開始時の値が残るため、失敗の判定には `check` を使います。

### State.check

`state.check(*values) -> None`

境界の成否と任意の追加値を [Status.check](#statuscheck) で検査します。

## Window

`model.run` が返す区間結果です。先頭行は開始境界から外部刻み1回後、最終行は区間終端です。

| 属性 | 形・型 | 意味 |
| --- | --- | --- |
| `end` | State | 継続に使う終端状態 |
| `time_seconds` | (k,) int64 | 計算開始から各外部ステップ終端までの経過秒 |
| `discharge` | (k, G) | 各地点の直前の外部刻みの平均流量（m³/s） |
| `gauge_depth` | (k, G) | 各地点の刻み終端の河道水深（m） |
| `balance` | Balance | 各刻み終端の水収支 |
| `status` | Status | `end.status` と同じ区間の成否 |

地点列は `model.gauge_names` 順です。地点なしでは両系列とも (k, 0) です。

`discharge` は[原版と同じ集計方法](../model.md#積分と勾配)を使います。河道の内部刻みごとに6段の流量を等重みで平均し、最小刻みでは末尾の評価値を使います。各値をその刻み幅で重み付けして外部刻みの平均を求めます。貯留の更新とは積分の重みが異なるため、平均流量から求めた流入・流出の差が貯留の増減と一致するとは限りません。

失敗時は全行で時刻が −1、地点系列と水収支が NaN になります。終端は開始境界の時刻と物理量を保ち、失敗情報を引き継ぎます。再試行には成功済みの開始状態を使います。

### Window.check

`window.check(*values) -> None`

区間の成否と任意の追加値を [Status.check](#statuscheck) で検査します。

## Balance

`window.balance` の各配列は (k,) で、単位は m³ です。降雨量と流出量は初期化または直近の `new_period` から累積します。累積浸透量は初期の浸透深を含み、`new_period` をまたいで引き継ぎます。

| 属性 | 各刻み終端の値 |
| --- | --- |
| `rain` | 累積降雨量 |
| `outflow` | 斜面・河道の流出口からの累積流出量 |
| `slope` | 斜面貯留量 |
| `river` | 河道貯留量 |
| `infiltration` | 累積浸透量 |
| `storage` | `slope + river + infiltration` |
| `residual` | 水収支残差。区間内の `storage_reference + rain − outflow − storage` |

## Status

`state.status` または `window.status` から取得します。JAX 変換内では成否を配列のまま扱えます。

| 属性 | 形・型 | 意味 |
| --- | --- | --- |
| `code` | () 整数 | 0 は成功。失敗理由を保持する診断値。理由の確認には `check` を使う |
| `ok` | () 真偽値 | 成功時に真。`vmap` 後は候補ごとに判定 |

入力値の違反、残り期間の超過、内部試行回数の不足、最小刻みでの許容差超過、出力系列・終端状態の非有限値や終端の負の水深・浸透深（−1e−12 m 未満）で失敗します。失敗は継続・補正・集計再開にも伝わります。

### Status.check

`status.check(*values) -> None`

JAX 変換の外で呼びます。`values` には損失や勾配などの数値配列やその PyTree を渡せます。全候補が成功し、渡した全要素が有限なら正常終了します。

- 空のバッチでは `ValueError`、1件でも失敗すると `ArithmeticError` になります。失敗件数と最大6件の原因を報告し、バッチでは該当位置も示します。
- 計算が成功しても、渡した値に NaN や無限大があれば `ArithmeticError` になります。微分結果を採用する前に `status.check(loss, grad)` で検査します。
