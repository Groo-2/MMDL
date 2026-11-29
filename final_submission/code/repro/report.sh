#!/usr/bin/env bash
# 평가가 끝난 결과의 요약과 비교. 문서의 수치와 같은지 판정한다(repro_report.py). GPU 필요 없음.
#   bash repro/report.sh
source "$(dirname "$0")/_common.sh"

log "요약 (MMMU validation)"
for t in "$BASE_TAG" "$OURS_TAG"; do
  if [[ -d "results/$t" || "$DRYRUN" == "1" ]]; then in_env "$EVAL_ENV" python lab/summarize_runs.py summary "results/$t"; fi
done
log "비교: 전체와 Music의 차이와 문항 단위 paired bootstrap 95% 신뢰구간"
in_env "$EVAL_ENV" python lab/summarize_runs.py compare "results/$BASE_TAG" "results/$OURS_TAG"
log "문서의 수치와 대조"
in_env "$EVAL_ENV" python lab/repro_report.py --base "results/$BASE_TAG" --model "results/$OURS_TAG"

# EXTRA=1로 평가했으면 MMMU-Pro, MMMU test도 비교한다
for b in $EXTRA_BENCHMARKS; do
  if [[ "$DRYRUN" == "1" || ( -d "results/$BASE_TAG/$b" && -d "results/$OURS_TAG/$b" ) ]]; then
    log "비교: $b"
    in_env "$EVAL_ENV" python lab/summarize_runs.py compare "results/$BASE_TAG/$b" "results/$OURS_TAG/$b"
    if [[ "$b" == mmmu_pro_* ]]; then in_env "$EVAL_ENV" python lab/pro_origin_split.py "results/$BASE_TAG/$b" "results/$OURS_TAG/$b"; fi
  fi
done
