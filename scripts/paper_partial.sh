#!/bin/sh
# Collects the figures of the partial-reward version of the paper into Graph/paper_partial/ (same layout as
# scripts/paper_allornothing.sh) and copies values.md. File copies only: run after scripts/paper_figs.sh (it calls this
# script at the end). Re-running replaces the folder's copies.
cd "$(dirname "$0")/.."
O=Graph/paper_partial
mkdir -p $O/main $O/appendix $O/check
rm -f $O/main/* $O/appendix/* $O/check/* $O/*.md
G=Graph/revise_ver1_partial/v2
LIST="
main|fig2_rq1_phase_3_1n_part|$G/rq1_phase_3_1n_part|RQ1 相図、GRU・線形・直交の 3 パネル（部分報酬、L4 = 未知 > 1/n、網羅率 75%）
main|fig3_rq1_reward_reset_part|$G/rq1_reward_reset_part|RQ1 左：全か無か vs 部分報酬（d=0–7）、右：部分報酬で Receiver reset あり / なし（d=0–3）
main|fig4_rq2_fixed12_main_part|$G/rq2_fixed12_main_part|RQ2 学習 12 通り固定、n と K（部分報酬、d=0–4）
main|fig5_rq3_probe_seq_part|$G/rq3_probe_seq_part|RQ3 位置プローブと交互作用率、両者逐次のみ（部分報酬、d=0、成功試行）
main|fig6_rq3_geometry_part|$G/rq3_geometry_part|図6 属性の違いを表すベクトル（部分報酬、成功試行）
appendix|app_rq1_phase_all_1n_part|$G/rq1_phase_all_1n_part|相図、Sender 5 種
appendix|app_rq1_phase_3_fixed12_part|$G/rq1_phase_3_fixed12_part|相図、学習 12 通り固定、3 パネル
appendix|app_rq1_phase_all_fixed12_part|$G/rq1_phase_all_fixed12_part|相図、学習 12 通り固定、Sender 5 種
appendix|app_rq1_reset_diff_part|$G/rq1_reset_diff_part|Receiver reset の効果（reset − なし、同じ n・シードで対にした差）
appendix|app_rq1_reset_by_sender_part|$G/rq1_reset_by_sender_part|Receiver reset あり / なし、Sender ごと（縦軸ラベルの重なり未修正）
appendix|app_rq2_fixed12_n_part|$G/rq2_fixed12_n_part|RQ2 n の半分だけ
appendix|app_rq2_fixed12_k_part|$G/rq2_fixed12_k_part|RQ2 K の半分だけ
appendix|app_rq3_geometry_all_d_part|$G/rq3_geometry_all_d_part|図6 の全 d 版
check|alt_rq1_reward_reset_part_2panel|$G/rq1_reward_reset_part_2panel|図3 の 2 パネル版（どちらを使うか要確認）
check|old_rq2_fixed12_main_part_d02|$G/rq2_fixed12_main_part_d02|RQ2 の d=0–2 版（d=0–4 で置き換え）
check|old_rq3_probe_seq_part_old|$G/rq3_probe_seq_part_old|位置プローブの旧版
"
{
  echo "# 部分報酬あり版の論文の図（$(date +%Y-%m-%d) にまとめたもの）"
  echo
  echo "元のファイルのコピーです（元はそのまま）。作成：\`scripts/paper_partial.sh\`。main = 本文（番号は全か無か版と同じ図番号）、appendix = 付録、check = 別案・旧版。数値は values.md（$G/values.md のコピー）。図1 ゲームの時刻の流れは報酬に関係しないので全か無か版と共通（サーバーに無い）。"
  echo
  echo "| 区分 | ファイル | 内容 | 元のファイル | 元の更新日時 | PDF |"
  echo "|---|---|---|---|---|---|"
} > $O/index.md
echo "$LIST" | while IFS='|' read -r d n src txt; do
  [ -z "$d" ] && continue
  if [ ! -f "$src.png" ]; then echo "| $d | **なし** | $txt | $src.png | — | — |" >> $O/index.md; continue; fi
  cp -p "$src.png" "$O/$d/$n.png"
  pdf=なし; [ -f "$src.pdf" ] && { cp -p "$src.pdf" "$O/$d/$n.pdf"; pdf=あり; }
  echo "| $d | $d/$n.png | $txt | $src.png | $(date -r "$src.png" +%m/%d-%H:%M) | $pdf |" >> $O/index.md
done
cp -p $G/values.md $O/values.md
cat $O/index.md
