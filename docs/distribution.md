# 利用条件と配布範囲

[河道幾何の回帰試験](verification/grid.md#河道幾何の回帰試験)には、自作格子について計測用に改変した RRI-CUI 1.4.2.7 の計算結果を定数として含めています。これらの値にも下記の原著作権と改変結果の表示条件が適用されます。

原 RRI モデルの著作権は土木研究所（ICHARM）にあります。この JAX 実装は RRI-CUI 1.4.2.7 を参照した非公式の二次的著作物です。詳細な許諾条件は [LICENSE](../LICENSE) および帰属表示 [NOTICE](../NOTICE) を参照してください。

[RRI モデルプログラム利用許諾規約](https://www.pwri.go.jp/icharm/research/rri/rri_contract_j.html)（[英語版](https://www.icharm.pwri.go.jp/icharm/research/rri/rri_contract_e.html)）は、結果の公表・頒布、改変、原ソースの大部分を開示しない範囲での二次著作物の公表・頒布を条件付きで認めています。本プロジェクトの作成者・コントリビュータが権利を持つ独自の Python/JAX 実装・文書部分には、変更のない Apache License, Version 2.0（全文：[Apache-2.0.txt](../LICENSES/Apache-2.0.txt)）を適用しています。原 RRI モデルの権利はこの Apache-2.0 許諾に含まれないため、RRI 由来の本ソフトウェアには原規約（二次著作物頒布時の土木研究所（ICHARM）の原著作権表示と表示条件の継承、営利利用時の `chizai@pwri.go.jp` への事前申請、土木研究所（ICHARM）の免責など）も併せて適用されます。また、計算結果の公表・頒布（Apache-2.0 の対象外）には、原規約に基づき原著作権が土木研究所（ICHARM）にある旨および改変プログラムによる結果である旨の表示が必要です。

同梱の [河道](../tests/fixtures/river-reference.json)、[斜面流・浸透](../tests/fixtures/surface-reference.json)、[適応刻み](../tests/fixtures/rk-reference.json)の参照値は、独自に作成した合成入力に対する計算結果です。原 RRI モデルプログラムの著作権は土木研究所（ICHARM）にあり、記録処理を追加した改変版 RRI-CUI 1.4.2.7 による結果を含みます。参照値や計算結果を公表・頒布する際は、この原著作権と改変プログラムによる結果である旨の両表示を引き継いでください。

このソース配布には原 Fortran ソース、公式ケース入力、外部データ、記録処理を加えた原版ソースやバイナリは含まれません。新しい比較に必要な原版と入力は利用者が取得し、その利用条件とアクセス管理条件を確認してください。[検証・追試手順](reproduction.md)

外部データの参照先：[HydroSHEDS v1](https://www.hydrosheds.org/products/hydrosheds)、[JAXA Global Rainfall Watch](https://sharaku.eorc.jaxa.jp/GSMaP/guide.html)。適用する製品版と出典は個別データの再配布前に確認してください。
