# 報酬遅延下の創発コミュニケーションにおける直交制約による構成的汎化（DEIM 論文）— 再現用コード

- `tankyu/toy/`：遅延シグナリングゲームの学習（`train.py` が1試行、`grids.py` が論文の実験条件の一覧と並列実行）
- `tankyu/figs/`：学習結果の json から論文の図を描く
- `scripts/`：Miyabi（PBS）用のジョブ

Python 3.11、`requirements.txt` の版を使いました。`scripts/env.sh` は `TANKYU_VENV` の仮想環境を読み込みます。
論文の d は、コードの `--delay` から 1 を引いた値です。

## 学習

```sh
qsub -v GRID=c75_seq_d13:c75_seq_d4 scripts/train.sh
```

グリッドの名前と中身は `tankyu/toy/grids.py` の `GRIDS` にあります。結果は `results/toy/<グリッド>/<条件>/delay{d}_seed{s}.json` に出ます。
1試行だけなら次のとおりです。

```sh
python -m tankyu.toy.train --delay 1 --seed 1 --out results/toy/c75_seq_d13/covmp_n5k2N19_orth_nofb/delay1_seed1.json \
  --n_attr 2 --n 5 --n_train 19 --sender orth --updates 10000 --eval_every 500 --save_models
```

## 図

```sh
qsub scripts/figures.sh
```

`Graph/paper_allornothing/`（全か無か版）と `Graph/paper_partial/`（部分報酬版）に、本文（`main/`）と付録（`appendix/`）の図が PNG で出ます。
