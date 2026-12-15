#!/bin/sh
#PBS -q regular-g
#PBS -l select=1
#PBS -l walltime=04:00:00
#PBS -W group_list=hp260130
#PBS -o LOG/toy_grid_o
#PBS -e LOG/toy_grid_e
# Toy-game runs: qsub -v GRID=c75_seq_d13:c75_seq_d4 scripts/toy_grid.sh (grids colon-separated, run in order; the
# grids are defined in tankyu/toy/grids.py, the paper's list is in docs/EXPERIMENTS.md). 64 runs in parallel on one
# node; finished runs are skipped and runs in progress in another job are claimed (grids.py), so several jobs can work on
# the same grids and a cut job is simply re-submitted until its log says "0 runs".
# Output: results/toy/<grid>/<condition>/delay{d}_seed{s}.json (+ .pt with the trained Sender / Receiver)
cd "${PBS_O_WORKDIR:-$(dirname "$0")/..}"
mkdir -p LOG
. scripts/env.sh
for g in $(echo "${GRID:?set GRID}" | tr ':,' '  '); do
  python -m tankyu.toy.grids --grid "$g" > "LOG/toy_grid.${PBS_JOBID:-local}.$g.txt" 2>&1
done
echo "=== exit code: $? ==="
