#!/usr/bin/env bash
# 우리 모델(dpo_dvmx1) 학습: 데이터 준비 -> DPO 학습 -> LoRA 병합. 약 2.3시간(RTX 4090).
#   bash repro/train_ours.sh
# 끝난 단계는 건너뛴다. 학습 중 끊겨도 같은 명령을 다시 실행하면 마지막 체크포인트에서 이어간다(--resume).
source "$(dirname "$0")/_common.sh"

bash repro/prepare_data.sh
bash repro/download_models.sh base

log "DPO 학습 (LoRA r64/α128, β 0.1, NLL 0.1, lr 5e-6 cosine, 누적 16쌍, seed 42, 1 epoch = 185스텝)"
if [[ "$DRYRUN" != "1" && -f "$OURS_DIR/final_lora/adapter_model.safetensors" ]]; then
  echo "  어댑터가 이미 있다($OURS_DIR/final_lora). 학습을 건너뜀. 다시 하려면 이 폴더를 지우세요."
else
  in_env "$TRAIN_ENV" python music_ft/train_dpo.py --data data/dpo/dpo_dv_mx.jsonl --output-dir "$OURS_DIR" \
    --epochs 1 --save-steps 20 --save-total-limit 3 --resume
fi

log "LoRA 병합 (평가는 합친 모델로 한다)"
if [[ "$DRYRUN" != "1" && -f "$OURS_DIR/merged/.merge_ok" ]]; then
  echo "  이미 합쳤다($OURS_DIR/merged). 건너뜀"
else
  in_env "$TRAIN_ENV" python music_ft/merge_lora.py --lora "$OURS_DIR/final_lora" --out "$OURS_DIR/merged" --low-memory
fi
log "우리 모델 준비 끝: $OURS_DIR/merged (어댑터 해시는 학습 난수 때문에 문서의 값과 다를 수 있다. README 참고)"
