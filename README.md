# DEIM2027

- `signaling/toy/`：遅延シグナリングゲーム（`env.py` がゲームの流れと報酬、`models.py` が Sender と Receiver、`evaluation.py` が評価、`train.py` が1試行の学習、`grids.py` が論文の実験条件の一覧と並列実行）
- `signaling/figs/`：学習結果の json から論文の図を描く
- `scripts/`：Miyabi（PBS）用のジョブ

Python 3.11、`requirements.txt` の版を使いました。`scripts/env.sh` は `VENV` で指定した仮想環境を読み込みます。
論文の d は、コードの `--delay` から 1 を引いた値です。

## 学習

```sh
qsub -v GRID=c75_seq_d13:c75_seq_d4 scripts/train.sh
```

グリッドの名前と中身は `signaling/toy/grids.py` の `GRIDS` にあります。結果は `results/toy/<グリッド>/<条件>/delay{d}_seed{s}.json` に出ます。
1試行だけなら次のとおりです。

```sh
python -m signaling.toy.train --delay 1 --seed 1 --out results/toy/c75_seq_d13/covmp_n5k2N19_orth_nofb/delay1_seed1.json \
  --n_attr 2 --n 5 --n_train 19 --sender orth --updates 10000 --eval_every 500 --save_models
```

`--save_models` を付けると、学習の最後に Sender と Receiver の重み（`state_dict`）と学習の引数を、json と同じ場所に `.pt` で保存します（例：`delay1_seed1.pt`）。途中の重みや最適化手法の状態は保存しません。論文の図では、図6（RQ3 幾何）が Sender の重みを読みます。`cov_n` と `cov_k` 以外のグリッドは保存します。

```python
import torch, signaling.figs.base
ck = torch.load("delay1_seed1.pt")   # {"sender": ..., "receiver": ..., "args": {...}}
sender = signaling.figs.base.load_sender("delay1_seed1.pt")   # 重みを読み込んだ Sender
```

## 図

```sh
qsub scripts/figures.sh
```

`Graph/paper_allornothing/`（全か無か版）と `Graph/paper_partial/`（部分報酬版）に、本文（`main/`）と付録（`appendix/`）の図が PNG で出ます。
