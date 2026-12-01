#!/usr/bin/env bash
# 학습 데이터 만들기: DeepVision 원본 -> 풀, MusiXQA 릴리스, 학습 쌍(DPO) 확인과 섞기. 단계마다 SHA-256을 확인한다.
# 끝난 단계는 해시가 맞으면 건너뛴다. GPU는 필요 없다.
#   bash repro/prepare_data.sh
source "$(dirname "$0")/_common.sh"

ok_hash() { [[ "$DRYRUN" != "1" && -f "$1" ]] && [[ "$(sha256_of "$1")" == "$2" ]]; }

log "1) DeepVision 수학 원본 (고정 revision d90619a3)"
PARQ=data/general/deepvision/math-77k.parquet
if ok_hash "$PARQ" "$SHA_DEEPVISION"; then echo "  이미 있고 해시가 같다. 건너뜀"; else
  in_env "$TRAIN_ENV" python -c "from huggingface_hub import hf_hub_download as d; d('skylenage/DeepVision-103K','math-77k.parquet',repo_type='dataset',revision='d90619a39b1d2db7815ec958f2d728c78daa80cb',local_dir='data/general/deepvision')"
  check_hash "$PARQ" "$SHA_DEEPVISION"
fi

log "2) DeepVision 풀 12,000문항 (영어, 이미지 1장, 객관식 또는 숫자 정답)"
POOL=data/general/dv_pool/train.jsonl
if ok_hash "$POOL" "$SHA_POOL"; then echo "  이미 있고 해시가 같다. 건너뜀"; else
  in_env "$TRAIN_ENV" python music_ft/build_general.py --parquet "$PARQ" --out-dir data/general/dv_pool --pool-size 12000
  check_hash "$POOL" "$SHA_POOL"
fi

log "3) MusiXQA 객관식 릴리스 (GitHub 릴리스, MIT 라이선스 원본 puar-playground/MusiXQA 기반)"
if [[ -d data/musixqa/images && -f data/musixqa/train_recipe.reviewed.jsonl ]]; then echo "  이미 풀려 있다. 건너뜀"; else
  run mkdir -p data/musixqa
  # curl, unzip이 없어도 되도록 환경의 파이썬으로 내려받고 푼다
  in_env "$TRAIN_ENV" python -c "import urllib.request as u, sys; u.urlretrieve(sys.argv[1], sys.argv[2])" "$MUSIXQA_URL" data/musixqa/_release.zip
  check_hash data/musixqa/_release.zip "$SHA_MUSIXQA_ZIP"
  in_env "$TRAIN_ENV" python -c "import zipfile, sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" data/musixqa/_release.zip data/musixqa
  run rm -f data/musixqa/_release.zip
fi

log "4) 학습 쌍 (저장소 data/dpo의 파일 = 학습에 쓴 쌍)을 복사하고 해시 확인"
run mkdir -p data/dpo
run cp ../data/dpo/dpo_dv.jsonl ../data/dpo/dpo_mx.jsonl data/dpo/
check_hash data/dpo/dpo_dv.jsonl "$SHA_PAIRS_DV"
check_hash data/dpo/dpo_mx.jsonl "$SHA_PAIRS_MX"

log "5) 두 쌍 파일을 이어 붙이고 seed 42로 섞기 (학습에 쓴 파일과 바이트 단위로 같아야 한다)"
in_env "$TRAIN_ENV" python music_ft/mix_dpo.py --inputs data/dpo/dpo_dv.jsonl data/dpo/dpo_mx.jsonl --out data/dpo/dpo_dv_mx.jsonl
check_hash data/dpo/dpo_dv_mx.jsonl "$SHA_PAIRS_MIXED"
log "데이터 준비 끝 (쌍 2,949개 = DeepVision 1,897 + MusiXQA 1,052)"
