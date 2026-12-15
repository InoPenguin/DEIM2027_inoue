#!/bin/sh
#PBS -q debug-g
#PBS -l select=1
#PBS -l walltime=00:30:00
#PBS -W group_list=hp260130
#PBS -o LOG/paper_figs_o
#PBS -e LOG/paper_figs_e
# Every figure and table of the paper from results/toy/ (after scripts/toy_grid.sh), then the two collections
# Graph/paper_allornothing/ and Graph/paper_partial/. The steps must run in this order (later steps read the output of
# earlier ones). PART (qsub -v PART=...) runs one step, so each fits in a 30-min debug-g job; without PART all run.
#   v1     figs_1128     Graph/paper_deim/figs_1128 (RQ3 geometry runs and RQ2 figures that v2 reuses)
#   all1   figs_1128_v2  Graph/revise_ver1 (+ tables.md), phase_1n, fig_paired
#   all2   fig_fixed12 (+ --d04), figs_part2 --only probe_all              (all-or-nothing reward)
#   part1  figs_part2 default parts                                         Graph/revise_ver1_partial/v2 (partial reward)
#   part2  figs_part2 --only phase12,reset_diff
#   collect  scripts/paper_allornothing.sh, scripts/paper_partial.sh (file copies, any node)
cd "${PBS_O_WORKDIR:-$(dirname "$0")/..}"
mkdir -p LOG
. scripts/env.sh
F=Graph/revise_ver1
want() { [ -z "$PART" ] || [ "$PART" = "$1" ]; }
want v1 && { python -m tankyu.toy.figs_1128 --out Graph/paper_deim/figs_1128 || exit 1; }
want all1 && { python -m tankyu.toy.figs_1128_v2 --only "" --out $F &&
               python -m tankyu.toy.phase_1n --out $F/phase_1n &&
               python -m tankyu.toy.fig_paired --out $F/paired || exit 1; }
want all2 && { python -m tankyu.toy.fig_fixed12 --out $F/fixed12 &&
               python -m tankyu.toy.fig_fixed12 --d04 --out $F/fixed12 &&
               python -m tankyu.toy.figs_part2 --only probe_all --out $F || exit 1; }
want part1 && { python -m tankyu.toy.figs_part2 --only "" || exit 1; }
want part2 && { python -m tankyu.toy.figs_part2 --only phase12,reset_diff || exit 1; }
want collect && { sh scripts/paper_allornothing.sh > /dev/null && sh scripts/paper_partial.sh > /dev/null || exit 1; }
echo "=== exit code: 0 (${PART:-all}) ==="
