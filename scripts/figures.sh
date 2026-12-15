#!/bin/sh
#PBS -q debug-g
#PBS -l select=1
#PBS -l walltime=00:30:00
#PBS -W group_list=hp260130
#PBS -o LOG/figures_o
#PBS -e LOG/figures_e
cd "${PBS_O_WORKDIR:-$(dirname "$0")/..}"
mkdir -p LOG
. scripts/env.sh
set -e
A=Graph/build/allornothing
P=Graph/build/partial
want() { [ -z "$PART" ] || [ "$PART" = "$1" ]; }
if want base; then
  python -m signaling.figs.base --out Graph/build/base
fi
if want allornothing1; then
  python -m signaling.figs.allornothing --out $A
  python -m signaling.figs.phase --out $A/phase
  python -m signaling.figs.remedies --out $A/remedies
fi
if want allornothing2; then
  python -m signaling.figs.rq2_fixed12 --out $A/fixed12
  python -m signaling.figs.partial --only probe_all --out $A
fi
if want partial1; then
  python -m signaling.figs.partial --out $P
fi
if want partial2; then
  python -m signaling.figs.partial --only phase12,reset_diff --out $P
fi
if want collect; then
  sh scripts/collect.sh
fi
echo "=== done (${PART:-all}) ==="
