#!/usr/bin/env bash
# 두 모델 "학습 + 평가"를 한 번에: 환경은 미리 준비돼 있어야 한다(bash repro/setup_env.sh).
#   bash repro/run_all.sh                 # 학습 + MMMU validation 평가 + 비교, 약 13~17시간(추정)
#   EXTRA=1 bash repro/run_all.sh         # + MMMU-Pro, MMMU test
source "$(dirname "$0")/_common.sh"
bash repro/train_all.sh
bash repro/eval_all.sh
