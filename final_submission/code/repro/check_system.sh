#!/usr/bin/env bash
# 시작하기 전에 머신이 조건을 만족하는지 점검한다. 설치할 수 없는 것(OS, GPU 드라이버)만 여기서 확인하고, 나머지(conda, 환경, 패키지, 모델, 데이터)는 스크립트가 설치한다.
#   bash repro/check_system.sh
source "$(dirname "$0")/_common.sh"

fail=0
ok()   { printf '  [통과] %s\n' "$*"; }
warn() { printf '  [주의] %s\n' "$*"; }
bad()  { printf '  [실패] %s\n' "$*"; fail=1; }

log "시스템 점검 (설치할 수 없는 조건만 확인)"
if [[ "$DRYRUN" == "1" ]]; then echo "+ (DRYRUN: 점검은 건너뜀. 확인 항목: Linux x86_64, curl/wget, NVIDIA 드라이버 CUDA 12 이상, GPU 메모리, 디스크 60GB, 인터넷, HF_TOKEN)"; exit 0; fi

# 1) OS: Miniconda 설치 파일이 Linux x86_64용이다
if [[ "$(uname -s)" == "Linux" && "$(uname -m)" == "x86_64" ]]; then ok "Linux x86_64"
else bad "Linux x86_64가 필요하다 (현재 $(uname -s) $(uname -m))"; fi

# 2) 내려받기 도구 (conda가 이미 있으면 필요 없다)
if find_conda; then ok "conda가 이미 있다 ($(command -v conda))"
elif command -v curl >/dev/null 2>&1 || command -v wget >/dev/null 2>&1; then ok "curl 또는 wget이 있다 (Miniconda를 내려받는다)"
else bad "curl 또는 wget이 필요하다 (conda가 없어서 Miniconda를 내려받아야 한다)"; fi

# 3) NVIDIA 드라이버: 우리가 설치할 수 없다. CUDA 12 이상이어야 한다
if command -v nvidia-smi >/dev/null 2>&1; then
  cuda="$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9]*\.[0-9]*\).*/\1/p' | head -1)"
  if [[ -n "$cuda" && "${cuda%%.*}" -ge 12 ]]; then ok "NVIDIA 드라이버 CUDA $cuda ($(nvidia-smi --query-gpu=name --format=csv,noheader | head -1))"
  else bad "드라이버의 CUDA 버전이 12 미만이다 ($cuda). 드라이버를 올려야 한다 (sudo 필요)"; fi
  mem="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)"
  if [[ "$mem" -ge 22000 ]]; then ok "GPU 메모리 ${mem}MiB"; else warn "GPU 메모리가 ${mem}MiB다. 학습과 평가는 24GB급(RTX 4090)에서 실행했다"; fi
else
  bad "nvidia-smi가 없다. NVIDIA GPU와 드라이버가 설치된 머신에서 실행하세요 (드라이버 설치에는 sudo가 필요해서 이 스크립트가 할 수 없다)"
fi

# 4) 디스크 (모델 25GB + 데이터 + 체크포인트 + 환경)
free_gb=$(( $(df -Pk "$HOME" | awk 'NR==2{print $4}') / 1024 / 1024 ))
if [[ "$free_gb" -ge 60 ]]; then ok "디스크 여유 ${free_gb}GB"; else warn "디스크 여유가 ${free_gb}GB다. 약 60GB가 필요하다"; fi

# 5) 인터넷
if command -v curl >/dev/null 2>&1; then
  if curl -fsS --max-time 15 -o /dev/null https://huggingface.co; then ok "huggingface.co에 접속된다"; else warn "huggingface.co에 접속하지 못했다 (모델과 데이터 내려받기에 필요)"; fi
fi

# 6) 토큰
if [[ -n "${HF_TOKEN:-}" || -f .env ]]; then ok "HF_TOKEN이 있다"
else warn "HF_TOKEN이 없다. 채점 judge(Llama-3.1-8B, gated)를 받는 단계에서 필요하다: export HF_TOKEN=<토큰>"; fi

if [[ "$fail" == "1" ]]; then echo; echo "필수 조건을 만족하지 못했다. 위 [실패] 항목을 해결한 뒤 다시 실행하세요." >&2; exit 2; fi
echo; echo "시스템 점검 통과. 나머지는 스크립트가 설치한다."
