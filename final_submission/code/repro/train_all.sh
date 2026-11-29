#!/usr/bin/env bash
# 두 모델 "학습"만: baseline 준비(내려받기, 학습 없음) + 우리 모델 DPO 학습과 병합. 약 2.5시간.
#   bash repro/train_all.sh
source "$(dirname "$0")/_common.sh"
bash repro/train_baseline.sh
bash repro/train_ours.sh
