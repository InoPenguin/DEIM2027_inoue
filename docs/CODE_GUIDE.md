# コードの説明

このリポジトリは、論文「報酬遅延下の創発コミュニケーションにおける直交制約による構成的汎化」の結果（遅延シグナリングゲーム = トイ）を再現するための最小限のコードです。使い方は README に、実験の一覧は `docs/EXPERIMENTS.md` にあります。この文書では、各ファイルが何をしているか、どうつながっているかを説明します。

---

## 1. 全体の流れ

```
学習
  scripts/train.sh ─→ tankyu/toy/grids.py ─→ tankyu/toy/train.py（1試行 = 1プロセス、64 並列）
                                                   └→ results/toy/<グリッド>/<条件>/delay{d}_seed{s}.json（+ .pt）

図表（学習はしない。json と .pt を読むだけ。コードはすべて tankyu/figs/）
  scripts/figures.sh（PART = 段）
    base           base.py          ─→ Graph/build/base/            （図6 の元データ、RQ2 の旧図）
    allornothing1  allornothing.py  ─→ Graph/build/allornothing/    （base の出力を読む。tables.md）
                   phase.py         ─→ Graph/build/allornothing/phase/
                   remedies.py      ─→ Graph/build/allornothing/remedies/
    allornothing2  rq2_fixed12.py   ─→ Graph/build/allornothing/fixed12/（rq2_cov75.py が tables.md と照合）
                   partial.py --only probe_all ─→ Graph/build/allornothing/（図5）
    partial1       partial.py       ─→ Graph/build/partial/         （部分報酬版、values.md）
    partial2       partial.py --only phase12,reset_diff
    collect        collect_allornothing.sh, collect_partial.sh ─→ Graph/paper_allornothing/, Graph/paper_partial/
```

計算はすべて qsub のジョブで実行します。`scripts/env.sh` が、仮想環境と PYTHONPATH をすべてのジョブで同じように設定します。

---

## 2. 遅延シグナリングゲーム（`tankyu/toy/`）

| ファイル | 中身 |
|---|---|
| `env.py` | ゲームの規則：学習と未知の組み合わせの分割（`fixed_n_split`）、課題の one-hot、1バッチの対戦（`play`） |
| `models.py` | Sender 6種と Receiver 3種、Receiver reset 用の初期化 |
| `evaluation.py` | 正解率、topsim、位置プローブ、交互作用率 |
| `train.py` | 入口。引数を読み、REINFORCE で学習して、結果を json に書く |

1回の学習（1条件 × 1シード）を行い、結果を json に書きます。

**ゲーム**

- 課題は K 個の属性の組 (a₁, …, a_K) で、各属性は 0〜n−1 の値をとります。
- Sender は課題を one-hot で見て、毎ステップ n 種類の記号を1つ出します。
- Receiver は課題を見ません。ステップ t に出た記号を、t+1 から見ます。
- Receiver は全 T = K·d ステップで毎回行動します（d = ゲームの d = `--delay`）。属性 j の区間は d ステップです。
  - 最初の d−1 ステップは「歩く」（行動 0）が正解です。
  - 最後の1ステップでは、属性の値が正解です。
  - 1ステップでも間違えると、その属性は不正解になります。
- 報酬（`--reward`）
  - `all`（全か無か）：全属性が正しいときだけ 1。
  - `partial`（部分報酬）：正しい属性の割合。評価はどちらも「全属性が正しい」割合です。
- 論文の d は、ゲームの d から 1 を引いた値です（論文の d = 0 はゲームの d = 1）。ゲームの d は 1 以上です。

**学習に使う組み合わせ（`--holdout fixed_n_mp`）**

学習に使う組み合わせを `--n_train` 通りに固定し、各属性の値の対（minimal pair）が学習に少なくとも1つずつ入るように選びます。残りが未知の組み合わせです。分け方はシードだけで決まります（論文の網羅率 75% と、学習 12 通り固定）。

**Sender（`--sender`）**

| 値 | グリッドの条件名 | 中身 |
|---|---|---|
| `gru` | `_gru` | 課題の埋め込みと自分の前の記号を、毎ステップ GRU に入れる |
| `gru1` | `_gru1` | 課題を最初に1回だけ GRU に入れる（入力1回の GRU） |
| `linear` | `_lin_nofb` | h₀ = Wx、h_{t+1} = A h_t、記号の確率 = softmax(U h_t + c)。A は制約なし |
| `spec` | `_spec_nofb` | 同上で、A の最大特異値を 1 に保つ（非拡大線形） |
| `orth` | `_orth_nofb` | 同上で、A を直交行列に保つ（直交 Sender） |
| `grut` | `_grut` | K 個の記号を1つのメッセージとしてまとめて出す GRU（Sender がタプルの対照条件） |

**Receiver と学習の変種**

| 引数 | 内容 |
|---|---|
| `--receiver step_tuple` / `joint` | 行動空間の比較（Sender がタプル / Receiver がタプル）。`joint` は全記号を読んでから全属性を一度に答える Receiver（`JointReceiver`） |
| `--receiver_reset_every 2500` | Receiver とその Adam を 2500 更新ごとに初期化（3回）。条件名の頭に `rr_` |
| `--reward partial` | 部分報酬 |
| `--optimizer`、`--lr` | 最適化手法の比較（表） |
| `--save_models` | 学習後のモデルを `.pt` で保存（RQ3 の幾何に使う）。乱数の引き方は変わらない |

**学習**

- REINFORCE で、ベースラインはバッチ平均の報酬です。エントロピー項（0.01）を加えます。
- Sender と Receiver は、別々の Adam（学習率 1e-3）で同時に更新します。バッチ 256、10,000 更新、隠れ次元 64 です。

**学習後に json に書く指標**

| 指標 | 意味 |
|---|---|
| `seen` / `unseen` | 既知・未知の課題での正解率（全属性が正しい割合）。貪欲に行動したときと、サンプリングしたとき |
| `topsim` | 記号列のハミング距離と、課題の属性の違いの数の、順位相関 |
| `probe` | 位置プローブ：既知の課題の記号列で「位置 × 記号」のナイーブベイズを学習し、未知の課題の各属性を当てられるか |
| `interaction_share` | 交互作用率：記号の対数確率を属性の和で近似したときの残差の割合。0 なら属性ごとに足し算で書ける |
| `curve`、`train_successes` | 学習曲線と、更新ごとの報酬を得たエピソード数 |
| `seconds` | 実行時間（これだけは実行ごとに変わる） |

---

## 3. `grids.py`：条件とグリッド、並列実行

- **`CONDITIONS`**：条件名から `train.py` の引数への対応です。例：`covmp_n5k2N19_orth_nofb` = K=2、n=5、学習 19 通り（`fixed_n_mp`）、直交 Sender。
- **`GRIDS`**：グリッド（条件 × ゲームの d × シード、追加の引数）の定義です。論文で使う 28 個だけで、一覧は `docs/EXPERIMENTS.md` にあります。
- **`EXT`**（`x50_all`、`x50_part`）：論文の図のグリッドのシード 21–50 を、元のグリッドのフォルダに追加します。
- **実行**：`python -m tankyu.toy.grids --grid <名前>` で、まだ結果がない試行だけを 64 並列で実行します（時間のかかる試行から）。実行中の試行は `<out>.claim` で印を付け、ほかのジョブは 45 分間それを飛ばします。

---

## 4. 図表のコード（`tankyu/figs/`）

学習はせず、`results/toy/` の json（と RQ3 の幾何では `.pt`）を読むだけです。出力は `Graph/` です。

**論文の図ごとのコード**

| ファイル | 内容 |
|---|---|
| `base.py` | 網羅率 75% の図表の土台。ほかの図のコードが、グリッドの場所（`runs`、`c75` など）、色、図の大きさ、信頼区間（`ci`）をここから import する。RQ3 の幾何の試行ごとの値を `rq3_geometry_runs.json` に書く |
| `allornothing.py` | 全か無か版の RQ1（行動空間、相図）、RQ3（位置プローブ、図6 幾何）、表（`tables.md`） |
| `phase.py` | 図2 RQ1 相図。レベル L4 = 既知の組み合わせのうち 2 通り以上に正解し（k = round(既知の正解率 × 学習の組み合わせ数) ≥ 2）、未知の正解率 > 1/n。各マスは 50 試行の累積多数決 |
| `remedies.py` | 図3 RQ1 対策：Receiver reset（d = 0–3）と部分報酬。同じ (n, シード) で対にした差 |
| `rq2_fixed12.py` | 図4 RQ2：学習 12 通り固定で n と K を変える。付録の相図 12 通り版 |
| `rq2_cov75.py` | 付録 RQ2 網羅率 75% 版（`rq2_fixed12.py` が使う） |
| `partial.py` | 部分報酬版の図すべて（相図、報酬と reset、RQ2、位置プローブ、幾何）と、全か無か版の図5 位置プローブ（`--only probe_all`）。数値は `values.md` |

**部品（`tankyu/figs/lib/`）**

| ファイル | 内容 |
|---|---|
| `analysis.py` | json の読み込み（`load`、`load_sender`）、相図のレベル（`level`、`maj`）、色・記号 |
| `d0.py`、`gru1.py` | 相図の境界線とタイトル（`draw_boundaries`、`TITLE`）、入力1回の GRU の読み込み。`base.py` が import する |
| `geometry.py` | RQ3 の幾何（属性の違いを表すベクトルの角度と大きさ、`geometry()`） |

---

## 5. 出力の場所

| 何 | 場所 |
|---|---|
| 試行ごとの結果 | `results/toy/<グリッド>/<条件>/delay{d}_seed{s}.json`（`.pt`） |
| 図表（途中） | `Graph/build/base/`、`Graph/build/allornothing/`、`Graph/build/partial/` |
| 論文の図のまとめ | `Graph/paper_allornothing/`、`Graph/paper_partial/`（`index.md` に一覧） |
| ジョブのログ | `LOG/` |

`results/`、`Graph/`、`LOG/` は git の管理外です。
