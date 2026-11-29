#!/usr/bin/env bash
# 모델 내려받기 (Hugging Face 캐시에 저장, 고정된 revision)
#   bash repro/download_models.sh base    # Qwen3-VL-4B-Instruct (학습의 시작점이자 baseline, 약 9GB)
#   bash repro/download_models.sh judge   # Llama-3.1-8B-Instruct (채점 judge, gated, HF_TOKEN 필요, 약 16GB)
#   bash repro/download_models.sh         # 둘 다
source "$(dirname "$0")/_common.sh"
WHICH="${1:-all}"
[[ "$WHICH" == base || "$WHICH" == judge || "$WHICH" == all ]] || { echo "사용법: bash repro/download_models.sh [base|judge|all]" >&2; exit 2; }

if [[ "$WHICH" != judge ]]; then
  log "baseline 모델 $BASE_REPO @ ${BASE_REV:0:8}"
  in_env "$EVAL_ENV" python -c "from huggingface_hub import snapshot_download as d; print(d('$BASE_REPO', revision='$BASE_REV'))"
fi
if [[ "$WHICH" != base ]]; then
  log "judge $JUDGE_REPO @ ${JUDGE_REV:0:8} (original/ 폴더는 받지 않는다)"
  need_token
  in_env "$EVAL_ENV" python -c "from huggingface_hub import snapshot_download as d; print(d('$JUDGE_REPO', revision='$JUDGE_REV', ignore_patterns=['original/*']))"
fi
