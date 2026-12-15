#!/bin/sh
# Collects the figures of the all-or-nothing version of the paper into Graph/paper_allornothing/ (main = body,
# appendix, check = older or alternative versions) and writes index.md. File copies only: run after
# scripts/paper_figs.sh (it calls this script at the end). Re-running replaces the folder's copies.
cd "$(dirname "$0")/.."
O=Graph/paper_allornothing
mkdir -p $O/main $O/appendix $O/check
rm -f $O/main/* $O/appendix/* $O/check/*
G=Graph/revise_ver1
# dir | name | source (without extension) | content
LIST="
main|fig2_rq1_phase_3_1n|$G/phase_1n/rq1_phase_3_1n|RQ1 相図、GRU・線形・直交の 3 パネル（L4 = 未知 > 1/n、網羅率 75%）
main|fig3_rq1_remedies_v2|$G/paired/rq1_remedies_v2|RQ1 対策：Receiver reset（d=0–3）と部分報酬
main|fig4_rq2_fixed12_main|$G/fixed12/rq2_fixed12_main_d04|RQ2 学習 12 通り固定、n と K（d=0–4）
main|fig6_rq3_geometry|$G/rq3_geometry|図6 属性の違いを表すベクトル（d=2、角度と大きさ）
main|fig5_rq3_probe_seq|$G/rq3_probe_seq|RQ3 位置プローブと交互作用率、両者逐次のみ（d=0、成功試行）
appendix|app_rq1_phase_all|$G/phase_1n/rq1_phase_all_1n|相図、Sender 5 種
appendix|app_rq1_phase_3_fixed12|$G/fixed12/rq1_phase_3_fixed12|相図、学習 12 通り固定、3 パネル
appendix|app_rq1_phase_all_fixed12|$G/fixed12/rq1_phase_all_fixed12|相図、学習 12 通り固定、Sender 5 種
appendix|app_rq2_cov75|$G/fixed12/rq2_cov75_appendix|RQ2 網羅率 75% 版
appendix|app_rq3_geometry_all_d|$G/rq3_geometry_all_d|図6 の d=0–2 版
check|old_rq1_action_space_delay_by_sender|$G/rq1_action_space_delay_by_sender|行動空間 3 条件（タプルを含む）。notuple の依頼で外れた可能性
check|old_rq3_probe_compact|$G/rq3_probe_compact|位置プローブ、タプル 2 条件を含む旧版（rq3_probe_seq で置き換え）
check|old_rq1_phase_2_1n|$G/phase_1n/rq1_phase_2_1n|相図 2 パネルの旧版（3 パネルで置き換え）
check|old_rq2_n_combined|$G/rq2_n_combined|RQ2 の旧版（網羅率が n で変わる、fixed12 で置き換え）
check|old_rq2_k_combined|$G/rq2_k_combined|RQ2 の旧版（K）
"
{
  echo "# 部分報酬なし版の論文の図（$(date +%Y-%m-%d) にまとめたもの）"
  echo
  echo "元のファイルのコピーです（元はそのまま）。作成：\`scripts/paper_allornothing.sh\`。main = 本文、appendix = 付録、check = 旧版や外した可能性のある図（使うかどうか要確認）。main の番号は論文の図番号（図1 ゲームの時刻の流れ Figures/game_delay.png はサーバーに無いので入れていない）。遅延と正解率の線グラフは 12/03 の依頼で本文から外したので入れていません。"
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
cat $O/index.md
echo "=== exit code: 0 ==="
