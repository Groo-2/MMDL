#!/usr/bin/env bash
# baseline 모델 준비. baseline은 파인튜닝하지 않은 원본 Qwen3-VL-4B-Instruct(고정 revision)라서 "학습"할 것이 없다.
# 이 스크립트는 우리 모델과 같은 형태로 baseline을 준비하는 단계다: 고정된 revision의 가중치를 내려받고 확인한다 (약 9GB).
#   bash repro/train_baseline.sh
source "$(dirname "$0")/_common.sh"

log "baseline = $BASE_REPO @ $BASE_REV (학습 없음, 원본 그대로)"
bash repro/download_models.sh base
log "baseline 준비 끝. 평가는 bash repro/eval_baseline.sh"
