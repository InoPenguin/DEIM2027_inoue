#!/bin/sh
cd "$(dirname "$0")/.."

A=Graph/build/allornothing
P=Graph/build/partial
ALLORNOTHING="
main|fig2_rq1_phase|$A/phase/rq1_phase_3_1n|RQ1 相図、GRU・線形・直交の 3 パネル
main|fig3_rq1_remedies|$A/remedies/rq1_remedies_v2|RQ1 対策：Receiver reset（d=0–3）と部分報酬
main|fig4_rq2_fixed12|$A/fixed12/rq2_fixed12_main_d04|RQ2 学習 12 通り固定、n と K（d=0–4）
main|fig5_rq3_probe|$A/rq3_probe_seq|RQ3 位置プローブと交互作用率（d=0、成功試行）
main|fig6_rq3_geometry|$A/rq3_geometry|RQ3 属性の違いを表すベクトル（d=2、角度と大きさ）
appendix|app_rq1_phase_all|$A/phase/rq1_phase_all_1n|相図、Sender 5 種
appendix|app_rq1_phase_3_fixed12|$A/fixed12/rq1_phase_3_fixed12|相図、学習 12 通り固定、3 パネル
appendix|app_rq1_phase_all_fixed12|$A/fixed12/rq1_phase_all_fixed12|相図、学習 12 通り固定、Sender 5 種
appendix|app_rq2_cov75|$A/fixed12/rq2_cov75_appendix|RQ2 網羅率 75% 版
appendix|app_rq3_geometry_all_d|$A/rq3_geometry_all_d|図6 の d=0–2 版
"
PARTIAL="
main|fig2_rq1_phase|$P/rq1_phase_3_1n_part|RQ1 相図、GRU・線形・直交の 3 パネル
main|fig3_rq1_reward_reset|$P/rq1_reward_reset_part|RQ1 左：全か無か vs 部分報酬（d=0–7）、右：Receiver reset あり / なし（d=0–3）
main|fig4_rq2_fixed12|$P/rq2_fixed12_main_part|RQ2 学習 12 通り固定、n と K（d=0–4）
main|fig5_rq3_probe|$P/rq3_probe_seq_part|RQ3 位置プローブと交互作用率（d=0、成功試行）
main|fig6_rq3_geometry|$P/rq3_geometry_part|RQ3 属性の違いを表すベクトル（成功試行）
appendix|app_rq1_phase_all|$P/rq1_phase_all_1n_part|相図、Sender 5 種
appendix|app_rq1_phase_3_fixed12|$P/rq1_phase_3_fixed12_part|相図、学習 12 通り固定、3 パネル
appendix|app_rq1_phase_all_fixed12|$P/rq1_phase_all_fixed12_part|相図、学習 12 通り固定、Sender 5 種
appendix|app_rq1_reset_diff|$P/rq1_reset_diff_part|Receiver reset の効果（同じ n・シードで対にした差）
appendix|app_rq1_reset_by_sender|$P/rq1_reset_by_sender_part|Receiver reset あり / なし、Sender ごと
appendix|app_rq2_fixed12_n|$P/rq2_fixed12_n_part|RQ2 n の半分だけ
appendix|app_rq2_fixed12_k|$P/rq2_fixed12_k_part|RQ2 K の半分だけ
appendix|app_rq3_geometry_all_d|$P/rq3_geometry_all_d_part|図6 の全 d 版
"

collect() {
  O=$1
  rm -f "$O"/main/* "$O"/appendix/* "$O"/index.md
  mkdir -p "$O/main" "$O/appendix"
  {
    echo "# $2"
    echo
    echo "main = 本文（番号は論文の図番号）、appendix = 付録。作成：\`scripts/collect.sh\`。"
    echo
    echo "| 区分 | ファイル | 内容 | 元のファイル |"
    echo "|---|---|---|---|"
  } > "$O/index.md"
  echo "$3" | while IFS='|' read -r d n src txt; do
    [ -z "$d" ] && continue
    if [ ! -f "$src.png" ]; then
      echo "| $d | **なし** | $txt | $src.png |" >> "$O/index.md"
      echo "missing: $src.png" >&2
      continue
    fi
    cp -p "$src.png" "$O/$d/$n.png"
    [ -f "$src.pdf" ] && cp -p "$src.pdf" "$O/$d/$n.pdf"
    echo "| $d | $d/$n.png | $txt | $src.png |" >> "$O/index.md"
  done
}

collect Graph/paper_allornothing "全か無か版の論文の図" "$ALLORNOTHING"
collect Graph/paper_partial "部分報酬版の論文の図" "$PARTIAL"
cp -p $P/values.md Graph/paper_partial/values.md
echo "-> Graph/paper_allornothing/, Graph/paper_partial/"
