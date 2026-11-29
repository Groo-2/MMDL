#!/usr/bin/env bash
# baseline 평가: MMMU validation 900문항 x seed 42, 43. baseline은 32,768토큰까지 도는 반복 루프가 많아 우리 모델보다 훨씬 오래 걸린다
# (우리 모델은 validation 한 seed에 약 1.6시간. 같은 조건에서 base는 MMMU-Pro standard10이 우리 모델 약 3.7시간 대비 약 12.5시간이었다. MMMU test는 수십 시간). EXTRA=1이면 MMMU-Pro와 MMMU test도.
#   bash repro/eval_baseline.sh
#   EXTRA=1 bash repro/eval_baseline.sh
# 결과: results/base_130/run_00, run_01 (validation), results/base_130/<벤치마크>/run_NN (그 외)
source "$(dirname "$0")/_common.sh"

bash repro/train_baseline.sh
bash repro/download_models.sh judge
eval_model "$BASE_TAG" "${BASE_REPO}@${BASE_REV}"
log "끝. 요약: bash repro/report.sh"
