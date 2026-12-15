#!/bin/sh
cd "$(dirname "$0")/.."
A=Graph/build/allornothing
P=Graph/build/partial

copy() {
  mkdir -p "$(dirname "$2")"
  cp -p "$1.png" "$2.png"
}

O=Graph/paper_allornothing
rm -rf $O
copy $A/phase/rq1_phase_3_1n              $O/main/fig2_rq1_phase
copy $A/remedies/rq1_remedies_v2          $O/main/fig3_rq1_remedies
copy $A/fixed12/rq2_fixed12_main_d04      $O/main/fig4_rq2_fixed12
copy $A/rq3_probe_seq                     $O/main/fig5_rq3_probe
copy $A/rq3_geometry                      $O/main/fig6_rq3_geometry
copy $A/phase/rq1_phase_all_1n            $O/appendix/rq1_phase_all
copy $A/fixed12/rq1_phase_3_fixed12       $O/appendix/rq1_phase_3_fixed12
copy $A/fixed12/rq1_phase_all_fixed12     $O/appendix/rq1_phase_all_fixed12
copy $A/fixed12/rq2_cov75_appendix        $O/appendix/rq2_cov75
copy $A/rq3_geometry_all_d                $O/appendix/rq3_geometry_all_d

O=Graph/paper_partial
rm -rf $O
copy $P/rq1_phase_3_1n_part               $O/main/fig2_rq1_phase
copy $P/rq1_reward_reset_part             $O/main/fig3_rq1_reward_reset
copy $P/rq2_fixed12_main_part             $O/main/fig4_rq2_fixed12
copy $P/rq3_probe_seq_part                $O/main/fig5_rq3_probe
copy $P/rq3_geometry_part                 $O/main/fig6_rq3_geometry
copy $P/rq1_phase_all_1n_part             $O/appendix/rq1_phase_all
copy $P/rq1_phase_3_fixed12_part          $O/appendix/rq1_phase_3_fixed12
copy $P/rq1_phase_all_fixed12_part        $O/appendix/rq1_phase_all_fixed12
copy $P/rq1_reset_diff_part               $O/appendix/rq1_reset_diff
copy $P/rq1_reset_by_sender_part          $O/appendix/rq1_reset_by_sender
copy $P/rq2_fixed12_n_part                $O/appendix/rq2_fixed12_n
copy $P/rq2_fixed12_k_part                $O/appendix/rq2_fixed12_k
copy $P/rq3_geometry_all_d_part           $O/appendix/rq3_geometry_all_d
cp -p $P/values.md $O/values.md
