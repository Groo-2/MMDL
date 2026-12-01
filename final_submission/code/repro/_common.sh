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

MINICONDA_DIR="${MINICONDA_DIR:-$HOME/miniconda3}"
MINICONDA_URL="${MINICONDA_URL:-https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh}"

# URL을 내려받는다. curl이 없으면 wget을 쓴다
fetch() {   # <url> <저장 경로>
  if command -v curl >/dev/null 2>&1; then curl -fsSL -o "$2" "$1"
  elif command -v wget >/dev/null 2>&1; then wget -q -O "$2" "$1"
  else echo "curl 또는 wget이 필요하다 (Miniconda를 내려받으려면). 둘 다 없으면 설치한 뒤 다시 실행하세요." >&2; return 1; fi
}

# conda를 PATH에 올린다 (새 셸에서 conda 명령이 안 보일 때가 있다). 찾으면 0, 없으면 1
find_conda() {
  command -v conda >/dev/null 2>&1 && return 0
  local c
  for c in "$MINICONDA_DIR" "$HOME/miniconda3" "$HOME/anaconda3" "/opt/conda"; do
    if [[ -f "$c/etc/profile.d/conda.sh" ]]; then
      set +u; source "$c/etc/profile.d/conda.sh"; set -u
      export PATH="$c/condabin:$PATH"
      command -v conda >/dev/null 2>&1 && return 0
    fi
  done
  return 1
}

# conda가 없으면 Miniconda를 설치한다 (sudo 필요 없음, $HOME 아래에만 설치). REPRO_ASSUME_NO_CONDA=1은 테스트용
ensure_conda() {
  if [[ "${REPRO_ASSUME_NO_CONDA:-0}" != "1" ]] && find_conda; then return 0; fi
  if [[ "$DRYRUN" == "1" ]]; then
    printf '+ [conda 없음] Miniconda 설치: 내려받기 %s -> bash 설치파일 -b -p %s\n' "$MINICONDA_URL" "$MINICONDA_DIR"
    return 0
  fi
  log "conda가 없어서 Miniconda를 $MINICONDA_DIR 에 설치한다 (sudo 필요 없음)"
  local installer; installer="$(mktemp /tmp/miniconda_installer.XXXXXX.sh)"
  fetch "$MINICONDA_URL" "$installer" || exit 2
  bash "$installer" -b -p "$MINICONDA_DIR" || { echo "Miniconda 설치에 실패했다." >&2; rm -f "$installer"; exit 2; }
  rm -f "$installer"
  find_conda || { echo "Miniconda를 설치했지만 conda를 찾지 못했다 ($MINICONDA_DIR)." >&2; exit 2; }
}

# 환경이 이 이름으로 존재하는지
env_exists() { conda env list | awk '{print $1}' | grep -qx "$1"; }

# conda 환경 안에서 명령을 실행한다. 사용: in_env <환경이름> <명령...>
# conda나 환경이 없으면 먼저 설치하고 만든다 (이미 있다고 가정하지 않는다)
in_env() {
  local env="$1"; shift
  if [[ "$SKIP_CONDA" == "1" ]]; then run "$@"; return; fi
  if [[ "$DRYRUN" == "1" ]]; then printf '+ [conda:%s] %s\n' "$env" "$*"; return; fi
  ensure_conda
  if ! env_exists "$env"; then
    log "conda 환경 $env 가 없어서 만든다 (repro/setup_env.sh)"
    if [[ "$env" == "$TRAIN_ENV" ]]; then bash repro/setup_env.sh train; else bash repro/setup_env.sh eval; fi
  fi
  printf '+ [conda:%s] %s\n' "$env" "$*"
  # 하위 셸에서 활성화한다 (인자에 ; ( ) 가 있어도 그대로 전달되고, 활성화는 이 명령 하나에만 적용된다)
  (
    source lab/activate_env.sh
    lab_activate_conda "$env" || { echo "conda 환경 $env 를 활성화하지 못했다. bash repro/setup_env.sh 를 먼저 실행해 보세요." >&2; exit 2; }
    export PYTHONUNBUFFERED=1
    "$@"
  )
}

# SHA-256 (리눅스 기본 도구만 쓴다. 파이썬이 없어도 된다)
sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
  elif command -v shasum >/dev/null 2>&1; then shasum -a 256 "$1" | cut -d' ' -f1
  else echo "sha256sum이 없다" >&2; return 1; fi
}

# 파일의 SHA-256이 기대값과 같은지 확인한다 (DRYRUN이면 건너뜀)
check_hash() {
  local file="$1" want="$2" got
  [[ "$DRYRUN" == "1" ]] && { echo "+ sha256 확인: $file"; return 0; }
  [[ -f "$file" ]] || { echo "파일이 없다: $file" >&2; exit 2; }
  got="$(sha256_of "$file")"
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
