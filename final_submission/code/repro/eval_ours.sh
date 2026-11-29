#!/usr/bin/env bash
# 우리 모델 평가: MMMU validation 900문항 x seed 42, 43 (약 3.2시간, 측정값). EXTRA=1이면 MMMU-Pro와 MMMU test도.
#   bash repro/eval_ours.sh
#   EXTRA=1 bash repro/eval_ours.sh
# 결과: results/dpo_dvmx1/run_00, run_01 (validation), results/dpo_dvmx1/<벤치마크>/run_NN (그 외)
source "$(dirname "$0")/_common.sh"

need_merged
bash repro/download_models.sh judge
eval_model "$OURS_TAG" "$OURS_DIR/merged"
log "끝. 요약: bash repro/report.sh"
