#!/usr/bin/env bash
# 환경 만들기. 아무것도 없는 머신에서 시작할 수 있다: 시스템 점검 -> conda가 없으면 설치 -> conda 환경 두 개(학습 mmdl: CUDA 12.9, 평가 mmdl130: CUDA 13) -> 패키지.
#   bash repro/setup_env.sh          # 둘 다
#   bash repro/setup_env.sh train    # 학습 환경만
#   bash repro/setup_env.sh eval     # 평가 환경만
# 이미 있는 환경은 다시 만들지 않고 패키지만 확인한다. 환경은 실습실에서 쓴 명령 그대로 만든다:
#   conda create -y -n <이름> -c conda-forge --override-channels python=3.12 pip tmux gcc_linux-64 gxx_linux-64
# (conda-forge 채널과 컴파일러 gcc, gxx를 함께 설치한다. sudo가 없는 머신에서 vLLM 등이 컴파일할 때 필요하다.)
source "$(dirname "$0")/_common.sh"
WHICH="${1:-all}"
[[ "$WHICH" == train || "$WHICH" == eval || "$WHICH" == all ]] || { echo "사용법: bash repro/setup_env.sh [train|eval|all]" >&2; exit 2; }

bash repro/check_system.sh

make_env() {   # <환경이름> <cu129|cu130>
  local env="$1" plan="$2"
  if [[ "$SKIP_CONDA" == "1" ]]; then
    # conda 없이: 현재 python 환경(없으면 .venv_lab)에 설치한다
    run env FORCE_PLAN="$plan" bash lab/setup_env.sh
    return
  fi
  ensure_conda
  if [[ "$DRYRUN" == "1" ]]; then
    printf '+ (환경 %s가 없으면) conda create -y -n %s -c conda-forge --override-channels python=3.12 pip tmux gcc_linux-64 gxx_linux-64\n' "$env" "$env"
  elif env_exists "$env"; then
    echo "  환경 $env 가 이미 있다. 패키지만 확인한다"
  else
    conda create -y -n "$env" -c conda-forge --override-channels python=3.12 pip tmux gcc_linux-64 gxx_linux-64
  fi
  # lab/setup_env.sh가 드라이버를 보고 torch, vLLM, trl, peft 등을 설치한다 (같은 환경에서 다시 실행해도 안전하다)
  run env FORCE_PLAN="$plan" CONDA_ENV="$env" bash lab/setup_env.sh
}

if [[ "$WHICH" != eval ]]; then log "학습 환경 $TRAIN_ENV (CUDA 12.9)"; make_env "$TRAIN_ENV" cu129; fi
if [[ "$WHICH" != train ]]; then log "평가 환경 $EVAL_ENV (CUDA 13)"; make_env "$EVAL_ENV" cu130; fi
log "환경 점검: python lab/env_triage.py (문제가 있으면 코드를 고치기 전에 이것부터)"
