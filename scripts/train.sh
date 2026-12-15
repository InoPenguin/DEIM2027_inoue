#!/bin/sh
#PBS -q regular-g
#PBS -l select=1
#PBS -l walltime=04:00:00
#PBS -W group_list=hp260130
#PBS -o LOG/train_o
#PBS -e LOG/train_e
cd "${PBS_O_WORKDIR:-$(dirname "$0")/..}"
mkdir -p LOG
. scripts/env.sh
for g in $(echo "${GRID:?set GRID}" | tr ':,' '  '); do
  python -m tankyu.toy.grids --grid "$g" > "LOG/train.${PBS_JOBID:-local}.$g.txt" 2>&1
done
echo "=== exit code: $? ==="
