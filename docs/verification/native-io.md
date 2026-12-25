# 通常実行の入出力

[通常実行](../../README.md#自分の-rri_inputtxt-を実行する)の入口は `rri run`。pytest は合成入力を生成するため外部資産は不要。直接入力 CLI の検査は、[外部データルート](../reproduction.md#外部データルートを準備する)と公式の `rectangle` 入力を用意してから実行する。保存物検査には登録ケースと `rri-verify` の実行記録を使う。

| 検査 | 実行先 |
| --- | --- |
| 未対応の入力設定、地下水初期値、鉛直・側方透水係数がともに正となるセルの拒否 | `uv run --locked pytest tests/execution/test_native_io.py` |
| 入力の上書き、同じ出力先の重複、シンボリックリンク、入力へのハードリンク、出力先ディレクトリの拒否 | 同テスト |
| 直接入力 CLI の外部入力パス、非対応設定、上書き保護、無関係なファイルの保存、実行中の逐次出力、単体パッケージ実行 | `uv run --locked python scripts/check_direct_input.py` |
| 河道と観測点を含む rectangle 派生ケースの入出力記録、格子と観測点、スナップショット時刻、チェックポイント、貯留表と観測系列の整合 | 以下の保存物検査 |

[検証・追試の準備](../reproduction.md#新しいjaxfortran比較を行う)に従って原版、`rectangle` 入力、Docker イメージを用意する。準備・JAX・原版の各コマンドが表示する保存ディレクトリを、順に `PREPARED`、`JAX_RUN`、`FORTRAN_RUN` に指定する。

```sh
uv run --locked rri-verify prepare rectangle-cal-train
uv run --locked rri-verify jax rectangle-cal-train
./scripts/ifx rectangle-cal-train
uv run --locked python scripts/check_native_io.py PREPARED JAX_RUN FORTRAN_RUN
```

保存物検査は両実行の入力ハッシュ、原版の出力ハッシュ、JAX のソース・依存関係の記録を照合する。斜面水深 `hs` と河床基準の河道水深 `hr` は m、流量 `qr` は出力時刻で終わる外部ステップ区間の平均 m³/s、貯留は m³。観測点の水深と流量はそれぞれの実行内で格子出力と一致することを確認する。原版の貯留表には初期状態の行があり、JAX の貯留系列は最初の完了ステップから始まる。検査に合格すると出力時刻、観測点名、格子の形状、貯留の項目と行数を JSON で表示する。
