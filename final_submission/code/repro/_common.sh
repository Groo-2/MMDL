#!/usr/bin/env bash
# repro/ 스크립트의 공통 설정과 도우미. 직접 실행하지 않고 다른 스크립트가 source 한다.
#
# 환경변수 (기본값)
#   TRAIN_ENV=mmdl        학습·병합 conda 환경 (CUDA 12.9). 없으면 repro/setup_env.sh가 만든다
#   EVAL_ENV=mmdl130      평가 conda 환경 (CUDA 13)
#   SKIP_CONDA=1          conda 환경을 바꾸지 않고 지금 셸의 python으로 모두 실행한다 (환경을 직접 준비한 경우)
#   DRYRUN=1              명령을 실행하지 않고 무엇을 실행할지만 출력한다
#   HF_TOKEN              Llama-3.1-8B judge(gated) 내려받기와 평가에 필요. 환경변수나 code/.env에만 두고 커밋하지 않는다

set -euo pipefail

CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$CODE_DIR"

TRAIN_ENV="${TRAIN_ENV:-mmdl}"
EVAL_ENV="${EVAL_ENV:-mmdl130}"
SKIP_CONDA="${SKIP_CONDA:-0}"
DRYRUN="${DRYRUN:-0}"

# 고정값 (README의 재현 절차와 같다)
BASE_REPO="Qwen/Qwen3-VL-4B-Instruct"
BASE_REV="ebb281ec70b05090aa6165b016eac8ec08e71b17"
BASE_TAG="base_130"
OURS_TAG="dpo_dvmx1"
OURS_DIR="results/${OURS_TAG}"
JUDGE_REPO="meta-llama/Llama-3.1-8B-Instruct"
JUDGE_REV="0e9e39f249a16976918f6564b8830bc894c89659"   # lab/preflight.py의 JUDGE_REVISION과 같아야 한다 (테스트가 확인한다)

SHA_DEEPVISION="e926644ba752ca4a22cd384c6d6518d572672984c002b88d827bb5e501e371c8"
SHA_POOL="677e8f3dfb68e83f4e97db035fb4e811e2c032147ed1525ef33b95f2c629c1c2"
SHA_MUSIXQA_ZIP="f34e1e334398dbbcaedc0b7161421e020f1db143b8c1443858eaea11fd0f1ea0"
SHA_PAIRS_DV="b2419a08c1228bfc626e5d5daa6ad22d5a98ea85c812f679a42d68327ac6ac25"
SHA_PAIRS_MX="d0937312c0c3898cf35fa8789706ec2989e8612601e26ce6f5d7c2779563e5da"
SHA_PAIRS_MIXED="a1b386dd6ff753383b26b5c83a1edba03b9b3e54594da26ae298e2d2c233b147"
MUSIXQA_URL="https://github.com/Groo-2/MMDL/releases/download/musixqa-mcq-pilot20-v1/musixqa_mcq_pilot20_v1.zip"

log() { printf '\n\033[1m[repro] %s\033[0m\n' "$*"; }

# 명령을 보여 주고 실행한다 (DRYRUN=1이면 보여 주기만 한다)
run() {
  printf '+ %s\n' "$*"
  [[ "$DRYRUN" == "1" ]] || "$@"
}

# conda를 PATH에 올린다 (새 셸에서 conda 명령이 안 보일 때가 있다). 없으면 중단한다
ensure_conda() {
  if ! command -v conda >/dev/null 2>&1; then
    for c in "$HOME/miniconda3" "$HOME/anaconda3" "/opt/conda"; do
      if [[ -f "$c/etc/profile.d/conda.sh" ]]; then set +u; source "$c/etc/profile.d/conda.sh"; set -u; break; fi
    done
  fi
  command -v conda >/dev/null 2>&1 || { echo "conda를 찾지 못했다. 설치하거나 SKIP_CONDA=1로 현재 python을 쓰세요 (README 참고)." >&2; exit 2; }
}

# conda 환경 안에서 명령을 실행한다. 사용: in_env <환경이름> <명령...>
in_env() {
  local env="$1"; shift
  if [[ "$SKIP_CONDA" == "1" ]]; then run "$@"; return; fi
  if [[ "$DRYRUN" == "1" ]]; then printf '+ [conda:%s] %s\n' "$env" "$*"; return; fi
  ensure_conda
  printf '+ [conda:%s] %s\n' "$env" "$*"
  # 하위 셸에서 활성화한다 (인자에 ; ( ) 가 있어도 그대로 전달되고, 활성화는 이 명령 하나에만 적용된다)
  (
    source lab/activate_env.sh
    lab_activate_conda "$env" || { echo "conda 환경 $env 를 활성화하지 못했다. bash repro/setup_env.sh 로 만드세요." >&2; exit 2; }
    export PYTHONUNBUFFERED=1
    "$@"
  )
}

# 파일의 SHA-256이 기대값과 같은지 확인한다 (DRYRUN이면 건너뜀)
check_hash() {
  local file="$1" want="$2" got
  [[ "$DRYRUN" == "1" ]] && { echo "+ sha256 확인: $file"; return 0; }
  [[ -f "$file" ]] || { echo "파일이 없다: $file" >&2; exit 2; }
  got="$(python3 -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$file")"
  if [[ "$got" != "$want" ]]; then
    echo "해시 불일치: $file" >&2; echo "  기대 $want" >&2; echo "  실제 $got" >&2; exit 3
  fi
  echo "  해시 일치: $file"
}

need_token() {
  if [[ -z "${HF_TOKEN:-}" && ! -f .env ]]; then
    echo "HF_TOKEN이 없다. judge(Llama-3.1-8B)는 gated 모델이라 필요하다: export HF_TOKEN=<토큰> (또는 code/.env). 토큰은 커밋하지 않는다." >&2
    [[ "$DRYRUN" == "1" ]] || exit 2
  fi
}

# ---- 평가 공통 ----
# 평가 설정: MMMU validation 900문항을 seed 42, 43 (RUNS_VAL=2). EXTRA=1이면 MMMU-Pro와 MMMU test도 평가한다.
#   RUNS_VAL=2            validation run 수 (seed 42, 43)
#   EXTRA=0               1이면 MMMU-Pro(standard10, vision)와 MMMU test도 평가 (시간이 매우 오래 걸린다. README 참고)
#   EXTRA_BENCHMARKS="mmmu_pro_standard10 mmmu_pro_vision mmmu_test"
#   RUNS_PRO=2  RUNS_TEST=1
RUNS_VAL="${RUNS_VAL:-2}"
EXTRA="${EXTRA:-0}"
EXTRA_BENCHMARKS="${EXTRA_BENCHMARKS:-mmmu_pro_standard10 mmmu_pro_vision mmmu_test}"
RUNS_PRO="${RUNS_PRO:-2}"
RUNS_TEST="${RUNS_TEST:-1}"

# 한 모델을 평가한다. 사용: eval_model <태그> <모델 경로 또는 repo@revision>
# 끝난 run은 건너뛰므로 끊겨도 같은 명령을 다시 실행하면 이어서 한다.
eval_model() {
  local tag="$1" spec="$2" b n
  need_token
  log "평가: $tag (MMMU validation, seed 42~$((41 + RUNS_VAL)))"
  in_env "$EVAL_ENV" python lab/eval_queue.py "${tag}=${spec}:${RUNS_VAL}"
  if [[ "$EXTRA" == "1" ]]; then
    for b in $EXTRA_BENCHMARKS; do
      if [[ "$b" == "mmmu_test" ]]; then n="$RUNS_TEST"; else n="$RUNS_PRO"; fi
      log "평가: $tag ($b, run ${n}개)"
      in_env "$EVAL_ENV" python lab/eval_queue.py --benchmark "$b" "${tag}=${spec}:${n}"
    done
  fi
}

# 합친 모델이 있는지 확인한다 (평가 전에)
need_merged() {
  [[ "$DRYRUN" == "1" ]] && return 0
  [[ -f "$OURS_DIR/merged/.merge_ok" ]] || {
    echo "합친 모델이 없다: $OURS_DIR/merged (.merge_ok). 먼저 bash repro/train_ours.sh 를 실행하세요." >&2; exit 2; }
}
