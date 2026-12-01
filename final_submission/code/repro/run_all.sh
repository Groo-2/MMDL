#!/usr/bin/env bash
# 두 모델 "학습 + 평가"를 한 번에. 아무것도 없는 머신에서 시작할 수 있다(conda, 환경, 모델, 데이터를 모두 이 스크립트가 준비한다).
#   bash repro/run_all.sh                 # 환경 준비 + 학습 + MMMU validation 평가 + 비교, 약 13~17시간(추정)
#   EXTRA=1 bash repro/run_all.sh         # + MMMU-Pro, MMMU test
# 오래 걸려서 접속이 끊겨도 계속되게 하려면: nohup bash repro/run_all.sh > run_all.log 2>&1 &   (진행은 tail -f run_all.log)
source "$(dirname "$0")/_common.sh"
bash repro/setup_env.sh
bash repro/train_all.sh
bash repro/eval_all.sh
