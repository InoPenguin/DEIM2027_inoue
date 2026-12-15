# 報酬遅延下の創発コミュニケーションにおける直交制約による構成的汎化（DEIM 論文）— 再現用コード

論文の結果（遅延シグナリングゲーム = トイの実験）を再現するための、最小限のコードです。論文の図表は、ここにある学習と図のコードだけで出せます。

- 学習：`tankyu/toy/`（ゲーム本体と、実験条件の定義・並列実行）
- 図表：`tankyu/figs/`（学習はせず、学習結果の json を読むだけ）

論文は「全か無かの報酬」版と「部分報酬」版の2つがあり、どちらの図もここから出ます。図の各点・各マスは、基本はシード 1–50 の 50 試行です。どの図がどのグリッドを読むか、各グリッドの試行数は `docs/EXPERIMENTS.md` にあります。

## 構成

```
scripts/
  env.sh                    ジョブ共通の環境（仮想環境・PYTHONPATH）
  train.sh                  学習：グリッド単位（qsub -v GRID=...）
  figures.sh                図表：論文の図と表をすべて描き、最後に下の 2 つで集める
  collect_allornothing.sh   全か無か版の図を Graph/paper_allornothing/ に集める
  collect_partial.sh        部分報酬版の図を Graph/paper_partial/ に集める
tankyu/toy/                 学習
  env.py                    ゲームの規則（学習と未知の組み合わせの分割、1バッチの対戦）
  models.py                 Sender と Receiver
  evaluation.py             評価の指標（正解率、topsim、位置プローブ、交互作用率）
  train.py                  1 条件 × 1 シードの学習（入口）
  grids.py                  条件名とグリッドの定義、まだ結果のない試行だけを 64 並列で実行
tankyu/figs/                図表（論文の図ごと）
  base.py                   土台：ほかの図が import する共通部品（グリッドの場所・色・大きさ・信頼区間）、図6 の元データ
  allornothing.py           全か無か版の RQ1（行動空間、相図）・RQ3（位置プローブ、図6 幾何）と表（tables.md）
  phase.py                  図2 RQ1 相図（L4 = 未知の正解率 > 1/n）
  remedies.py               図3 RQ1 対策（Receiver reset と部分報酬）
  rq2_fixed12.py            図4 RQ2 学習 12 通り固定、付録の相図 12 通り版
  rq2_cov75.py              付録 RQ2 網羅率 75% 版
  partial.py                部分報酬版の図すべてと、全か無か版の図5（位置プローブ）
  lib/                      上の図のコードが import する部品
    analysis.py             読み込み・相図のレベル・色
    d0.py、gru1.py          相図の境界線・タイトル、入力1回の GRU の扱い
    geometry.py             RQ3 の幾何の計算
docs/EXPERIMENTS.md         実験（グリッド）の一覧と、論文の図との対応
docs/CODE_GUIDE.md          コードの説明
```

## 準備

Python 3.11 と `requirements.txt` の版（torch 2.10、numpy 1.26、scipy 1.12、matplotlib 3.10）を使いました。`scripts/env.sh` は `TANKYU_VENV` で指定した仮想環境を読み込み、リポジトリのルートを PYTHONPATH に入れます。ジョブのスクリプトは Miyabi（PBS、グループ hp260130）用です。ほかの計算機では `#PBS` の行を書き換えるか、リポジトリのルートで `sh scripts/...` として直接実行してください。

## 再現の手順

### 1. 学習

```sh
qsub -v GRID=c75_seq_d13:c75_seq_d4:c75_seq_d58:c75_seq_d58b scripts/train.sh
```

- 1ジョブで 1 ノード、64 試行を並列に実行します。1試行は 2〜15 分です。
- 終わった試行は飛ばします。ほかのジョブが実行中の試行も飛ばすので、同じグリッドに複数のジョブを投入できます。時間切れになったら、ログ（`LOG/train.<ジョブ>.<グリッド>.txt`）の最初の行が `0 runs` になるまで再投入してください。
- 結果は `results/toy/<グリッド>/<条件>/delay{d}_seed{s}.json` に出ます。`--save_models` 付きのグリッドは、学習後のモデル（`.pt`）も出ます。
- シード 21–50 は `GRID=x50_all`（全か無か）と `GRID=x50_part`（部分報酬）で、元のグリッドのフォルダに追加されます。
- 論文に必要なグリッドは `docs/EXPERIMENTS.md` にあります。

`train.py` は乱数の引き方を固定しているので、同じ引数・同じシードなら同じ結果（json の値が、実行時間 `seconds` 以外すべて同じ）になる作りです。この一致は 2026-11-16 の版で約100試行について確かめました。それ以降に足した機能（部分報酬、Receiver reset、学習の組み合わせの固定など）については、学習し直しての確認はしていません。

### 2. 図表

すべてのグリッドが終わってから実行します。

```sh
qsub scripts/figures.sh                       # 全部を1ジョブで
qsub -v PART=base scripts/figures.sh          # 1段ずつ（30 分の debug-g に収める場合）
```

段は次の順に実行してください。後の段は前の段の出力を読みます。

| 段（PART） | 実行するコード | 出力 |
|---|---|---|
| `base` | `figs/base.py` | `Graph/build/base/`（図6 の元データ `rq3_geometry_runs.json` など） |
| `allornothing1` | `figs/allornothing.py`、`phase.py`、`remedies.py` | `Graph/build/allornothing/`（`phase/`、`remedies/`、`tables.md`） |
| `allornothing2` | `figs/rq2_fixed12.py`（`--d04` も）、`partial.py --only probe_all` | `Graph/build/allornothing/`（`fixed12/`、図5） |
| `partial1` | `figs/partial.py` | `Graph/build/partial/`（`values.md`） |
| `partial2` | `figs/partial.py --only phase12,reset_diff` | 同上 |
| `collect` | `collect_allornothing.sh`、`collect_partial.sh` | 下の 2 つのフォルダ |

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

tzkwkblab/tankyu2026 の main（`4b35586`）から、論文で使うトイの部分だけを移したものです。
