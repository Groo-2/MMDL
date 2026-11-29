#!/usr/bin/env bash
# 두 모델 "평가"만: 우리 모델과 baseline을 같은 조건으로 평가하고 비교한다. 학습된(병합된) 우리 모델이 먼저 있어야 한다.
#   bash repro/eval_all.sh                # MMMU validation 900문항 x seed 42, 43 (우리 모델 약 3시간 + base 약 7~11시간, 추정)
#   EXTRA=1 bash repro/eval_all.sh        # + MMMU-Pro, MMMU test (매우 오래 걸린다. README의 시간 표 참고)
source "$(dirname "$0")/_common.sh"
bash repro/eval_ours.sh
bash repro/eval_baseline.sh
bash repro/report.sh
