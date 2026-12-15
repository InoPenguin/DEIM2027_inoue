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
A=Graph/build/allornothing
want() { [ -z "$PART" ] || [ "$PART" = "$1" ]; }
want base && { python -m tankyu.figs.base --out Graph/build/base || exit 1; }
want allornothing1 && { python -m tankyu.figs.allornothing --only "" --out $A &&
                        python -m tankyu.figs.phase --out $A/phase &&
                        python -m tankyu.figs.remedies --out $A/remedies || exit 1; }
want allornothing2 && { python -m tankyu.figs.rq2_fixed12 --out $A/fixed12 &&
                        python -m tankyu.figs.rq2_fixed12 --d04 --out $A/fixed12 &&
                        python -m tankyu.figs.partial --only probe_all --out $A || exit 1; }
want partial1 && { python -m tankyu.figs.partial --only "" --out Graph/build/partial || exit 1; }
want partial2 && { python -m tankyu.figs.partial --only phase12,reset_diff --out Graph/build/partial || exit 1; }
want collect && { sh scripts/collect_allornothing.sh > /dev/null && sh scripts/collect_partial.sh > /dev/null || exit 1; }
echo "=== exit code: 0 (${PART:-all}) ==="
