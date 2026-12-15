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
rc=0
for g in $(echo "${GRID:?set GRID}" | tr ':,' '  '); do
  python -m signaling.toy.grids --grid "$g" > "LOG/train.${PBS_JOBID:-local}.$g.txt" 2>&1 || { echo "failed: $g"; rc=1; }
done
echo "=== done (exit $rc) ==="
exit $rc
