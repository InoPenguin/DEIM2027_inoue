# 報酬遅延下の創発コミュニケーションにおける直交制約による構成的汎化（DEIM 論文）— 再現用コード

論文の結果（遅延シグナリングゲーム = トイの実験）を再現するための、最小限のコードです。論文の図表は、ここにある学習と図のコードだけで出せます。

- 学習：`tankyu/toy/game.py`（1試行）、`tankyu/toy/grids.py`（論文のグリッドの定義と並列実行）
- 図表：`tankyu/toy/figs_*.py` ほか（学習はせず、学習結果の json を読むだけ）

論文は「全か無かの報酬」版と「部分報酬」版の2つがあり、どちらの図もここから出ます。図の各点・各マスは、基本はシード 1–50 の 50 試行です。どの図がどのグリッドを読むか、各グリッドの試行数は `docs/EXPERIMENTS.md` にあります。

## 構成

```
scripts/env.sh                 ジョブ共通の環境（仮想環境・PYTHONPATH）
scripts/toy_grid.sh            学習：グリッド単位（qsub -v GRID=...）
scripts/paper_figs.sh          図表：論文の図と表をすべて描き、Graph/paper_allornothing・Graph/paper_partial にまとめる
scripts/paper_allornothing.sh  全か無か版の図を Graph/paper_allornothing/ に集める（paper_figs.sh が最後に呼ぶ）
scripts/paper_partial.sh       部分報酬版の図を Graph/paper_partial/ に集める（同上）
tankyu/toy/game.py             遅延シグナリングゲーム（K 属性、5種の Sender、毎ステップ行動する Receiver）
tankyu/toy/grids.py            条件名とグリッドの定義、まだ結果のない試行だけを 64 並列で実行
tankyu/toy/analysis.py         共通の読み込み・指標・描画の部品
tankyu/toy/figs_1128.py        網羅率 75% の図表の土台（他の図のコードが import する共通部品も）
tankyu/toy/figs_1128_v2.py     RQ1・RQ3 の図の改訂版と表（tables.md）
tankyu/toy/phase_1n.py         RQ1 相図（L4 = 未知の正解率 > 1/n）
tankyu/toy/fig_paired.py       RQ1 対策（Receiver reset と部分報酬）、シードで対にした差
tankyu/toy/fig_fixed12.py      RQ2 学習 12 通り固定、相図の 12 通り版
tankyu/toy/fig_rq2_cov75.py    RQ2 網羅率 75% 版（付録）
tankyu/toy/figs_part2.py       部分報酬版の図すべてと、全か無か版の RQ3 位置プローブ
tankyu/toy/analysis_d0.py、analysis_gru1_all.py、geometry.py、verify.py   上の図のコードが import する部品
docs/EXPERIMENTS.md            実験（グリッド）の一覧と、論文の図との対応
docs/CODE_GUIDE.md             コードの説明
```

## 準備

Python 3.11 と `requirements.txt` の版（torch 2.10、numpy 1.26、scipy 1.12、matplotlib 3.10）を使いました。`scripts/env.sh` は `TANKYU_VENV` で指定した仮想環境を読み込み、リポジトリのルートを PYTHONPATH に入れます。ジョブのスクリプトは Miyabi（PBS、グループ hp260130）用です。ほかの計算機では `#PBS` の行を書き換えるか、リポジトリのルートで `sh scripts/...` として直接実行してください。

## 再現の手順

### 1. 学習

```sh
qsub -v GRID=c75_seq_d13:c75_seq_d4:c75_seq_d58:c75_seq_d58b scripts/toy_grid.sh
```

- 1ジョブで 1 ノード、64 試行を並列に実行します。1試行は 2〜15 分です。
- 終わった試行は飛ばします。ほかのジョブが実行中の試行も飛ばすので、同じグリッドに複数のジョブを投入できます。時間切れになったら、ログ（`LOG/toy_grid.<ジョブ>.<グリッド>.txt`）の最初の行が `0 runs` になるまで再投入してください。
- 結果は `results/toy/<グリッド>/<条件>/delay{d}_seed{s}.json` に出ます。`--save_models` 付きのグリッドは、学習後のモデル（`.pt`）も出ます。
- シード 21–50 は `GRID=x50_all`（全か無か）と `GRID=x50_part`（部分報酬）で、元のグリッドのフォルダに追加されます。
- 論文に必要なグリッドは `docs/EXPERIMENTS.md` にあります。

`game.py` は乱数の引き方を固定しているので、同じ引数・同じシードなら同じ結果（json の値が、実行時間 `seconds` 以外すべて同じ）になる作りです。この一致は 2026-11-16 の版で約100試行について確かめました。それ以降に足した機能（部分報酬、Receiver reset、学習の組み合わせの固定など）については、学習し直しての確認はしていません。

### 2. 図表

すべてのグリッドが終わってから実行します。

```sh
qsub scripts/paper_figs.sh                     # 全部を1ジョブで
# 30 分の debug-g に収めるなら、順番に PART=v1, all1, all2, part1, part2, collect
qsub -v PART=v1 scripts/paper_figs.sh
```

順番を守ってください。後の段は前の段の出力を読みます（例：`v1` が書く `Graph/paper_deim/figs_1128/rq3_geometry_runs.json` を `all1` が読む）。

最後に次の2つのフォルダができます。それぞれに `index.md`（図の一覧と元のファイル）があります。

| フォルダ | 中身 |
|---|---|
| `Graph/paper_allornothing/` | 全か無か版：`main/`（本文の図2〜6）、`appendix/`（付録）、`check/`（旧版・別案） |
| `Graph/paper_partial/` | 部分報酬版：同じ構成、数値は `values.md` |

図は横幅 17 cm（2段組）または 8 cm（1段）、文字 9 pt です。PNG は 300 dpi、PDF はフォントを埋め込んであります。

このリポジトリだけで図を一から作り直して、論文の図と比べる確認はまだしていません。

## 用語

- **d**：論文の遅延。コードの `--delay`（ゲームの d）から 1 を引いた値です。論文の d = 0 はゲームの d = 1 で、記号と行動を 1 ステップずつ交わし、余分な待ちがありません。グリッド名の `d13`、`d58` などはゲームの d です。
- **網羅率 75%**：K = 2、n = 4, 5, 6, 7 で、学習に使う組み合わせを 12 / 19 / 27 / 37 通りにします（`--holdout fixed_n_mp`。各属性の値の対が少なくとも1つずつ入るように選び、分け方はシードだけで決まる）。
- **学習 12 通り固定**：n や K を変えても、学習に使う組み合わせを 12 通りに固定します（網羅率は n、K とともに下がる）。
- **Sender**：GRU（`gru`）、入力1回の GRU（`gru1`）、線形（`lin_nofb`）、非拡大線形（`spec_nofb`）、直交（`orth_nofb`）の5種です。

## 元のリポジトリとの関係

tzkwkblab/tankyu2026 の main（`4b35586`）から、論文で使うトイの部分だけを移したものです。以前の版にあった配達環境（OvercookedV2）の実験は論文に載せていないので、外しました（`e3f17f3` までの履歴に残っています）。
