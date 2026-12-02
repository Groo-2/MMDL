# MMDL: Qwen3-VL-4B-Instruct의 MMMU / MMMU-Pro 성능 개선

멀티모달 딥러닝 팀 프로젝트. 기본 모델 `Qwen/Qwen3-VL-4B-Instruct`(revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`, bf16)를 파인튜닝해서 MMMU와 MMMU-Pro 성능을 baseline보다 높인다.
**평가 원칙**: MMMU validation으로 조정하고, MMMU test와 MMMU-Pro test로 최종 평가한다. MMMU dev는 학습과 평가에 쓰지 않았다(학습 데이터와의 중복 제거 대조에만 썼다). 모든 학습 데이터는 MMMU, MMMU-Pro와 중복을 제거했다.

## 저장소 구성
| 경로 | 내용 |
|---|---|
| [`assignment/assignment1.md`](assignment/assignment1.md) | **과제 1: baseline 평가 보고서** (환경, 프롬프트, 생성 설정, 채점 방식, 과목별 결과, 공식 수치와의 비교, 격차 분석) |
| [`baseline/`](baseline/) | **baseline 평가 코드**(평가 파이프라인). 실행 방법은 [`baseline/README_mmmu_eval.md`](baseline/README_mmmu_eval.md), baseline 결정 과정은 [`baseline/reports/baseline_decision.md`](baseline/reports/baseline_decision.md) |
| [`reports/mmmu_baseline.md`](reports/mmmu_baseline.md) | 과제 1 보고서 원본(`assignment/assignment1.md`와 같은 내용) |
| [`final_submission/`](final_submission/README.md) | **최종 제출(파인튜닝)**: 파인튜닝 코드와 평가 코드(`code/`), 실험 설정과 결과 문서(`report/`), 학습 쌍(`data/dpo/`), 재현 절차([`REPRODUCE.md`](final_submission/REPRODUCE.md)), 실험별 위치 색인([`EXPERIMENTS.md`](final_submission/EXPERIMENTS.md)) |

## 결과 요약 (MMMU validation 900문항, 같은 환경에서 seed 42·43 평균)
| 모델 | 전체 | Music(30문항) |
|---|---|---|
| baseline (Qwen3-VL-4B-Instruct) | 61.56% | 18.3% |
| **제출 모델** (DeepVision 수학 쌍 + MusiXQA 악보 쌍으로 DPO) | **65.89%** (+4.33%p, 95% 구간 [+2.44, +6.22]) | **43.3%** (+25.0%p, [+10.0, +40.0]) |

- 이득은 base가 32,768토큰 안에 끝내지 못하던 문항(반복 루프)이 답을 내게 된 데서 온다. 끝낸 문항의 정확도는 그대로여서 새 지식이 늘었다는 증거는 없다.
- 여러 후보를 validation 점수로 비교해 골랐으므로 선택 편향이 있다. 자세한 해석과 한계는 [`final_submission/README.md`](final_submission/README.md).
- **MMMU-Pro와 MMMU test**(seed 42 한 번): Pro standard 53.99% (baseline 51.97%), Pro vision 51.85% (baseline 48.84%), MMMU test 60.22% → 65.12%(+4.90%p, 95% 구간 [+4.13, +5.70]). 표와 해석, 한계는 [`final_submission/README.md`](final_submission/README.md)의 "추가 평가".

## 재현 (명령 몇 줄로 학습부터 평가까지)
모델 가중치는 저장소에 없으므로 **학습부터 다시** 한다. 학습에 쓴 쌍 파일과 데이터 변환 코드, 해시는 모두 저장소에 있다.

**머신에 이것만 있으면 된다** (스크립트가 설치할 수 없는 것들):
- Linux x86_64 PC (sudo는 필요 없다)
- NVIDIA GPU 1장(RTX 4090 24GB에서 실행했다)과 드라이버. `nvidia-smi`가 동작하고 `CUDA Version`이 12 이상이어야 한다
- `git`, `curl`(또는 `wget`), 인터넷, 디스크 여유 약 60GB
- Hugging Face 토큰(`HF_TOKEN`). 채점 judge인 `meta-llama/Llama-3.1-8B-Instruct`는 gated 모델이라 계정에서 사용 승인을 받아 둬야 한다. 토큰은 환경변수에만 두고 커밋하지 않는다

**conda, 가상환경, 패키지, 모델, 데이터는 스크립트가 모두 준비한다.** conda가 없으면 Miniconda를 `$HOME/miniconda3`에 설치하고, 학습용(`mmdl`, CUDA 12.9)과 평가용(`mmdl130`, CUDA 13) 가상환경을 만들고, 모델과 데이터를 내려받는다. 처음에 `bash repro/check_system.sh`가 위 조건을 점검해서 부족한 것을 알려 준다.

### 1. 한 번에 실행: 환경 → 학습 → 평가 → 비교
```bash
git clone https://github.com/Groo-2/MMDL.git
cd MMDL/final_submission/code          # 이후 모든 명령은 이 폴더에서 실행한다
export HF_TOKEN=<본인 토큰>
nohup bash repro/run_all.sh > run_all.log 2>&1 &     # 아래 1~8을 처음부터 끝까지 실행한다
tail -f run_all.log                                   # 진행 보기 (Ctrl+C는 보기만 끝낸다. 작업은 계속된다)
```
`run_all.sh`는 환경 세팅만 하는 명령이 아니라 **학습과 평가, 비교까지 전부** 실행한다. 순서는 다음과 같다.
1. **환경**: 시스템 점검, Miniconda 설치(없을 때), 가상환경 두 개 생성(학습용 `mmdl`, 평가용 `mmdl130`)과 패키지 설치
2. **모델 내려받기**: Qwen3-VL-4B-Instruct(baseline이자 학습의 시작점), Llama-3.1-8B-Instruct(채점 judge)
3. **학습 데이터 준비**: DeepVision 수학 원본과 MusiXQA 릴리스를 받아 해시를 확인하고, 학습 쌍 2,949개(DeepVision 1,897 + MusiXQA 1,052)를 만든다
4. **우리 모델 학습**: DPO(LoRA r64/α128, β 0.1, 1에폭 185스텝) → `results/dpo_dvmx1/final_lora`
5. **LoRA 병합**: `results/dpo_dvmx1/merged` (평가는 합친 모델로 한다)
6. **우리 모델 평가**: MMMU validation 900문항 × seed 42, 43
7. **baseline 평가**: 같은 조건으로 baseline 평가
8. **비교와 판정**: 두 모델의 정확도와 95% 신뢰구간, 문서의 수치와 대조

`nohup`으로 실행하면 접속이 끊겨도 계속되고, 끊긴 뒤 같은 명령을 다시 실행하면 끝난 단계와 문항은 건너뛰고 이어서 한다.

### 2. 단계별로 실행: 학습과 평가를 따로
아래 명령은 각각 독립적으로 실행할 수 있고, 필요한 환경이 없으면 스스로 만든다(위 1번의 `git clone`, `cd`, `export HF_TOKEN`만 먼저 하면 된다).

**환경만 먼저 만들기** (위 1단계)
```bash
bash repro/setup_env.sh
```

**우리 모델 학습** (위 2~5단계, 약 2.5시간 + 내려받기)
```bash
bash repro/train_ours.sh
```
- 하는 일: 모델과 데이터를 받고 학습 쌍을 만든 뒤, DPO로 학습하고 LoRA를 병합한다. 학습 중 끊겨도 같은 명령을 다시 실행하면 마지막 체크포인트에서 이어간다.
- 결과: `results/dpo_dvmx1/final_lora/`(어댑터), `results/dpo_dvmx1/merged/`(합친 모델)

**baseline 준비** (baseline은 파인튜닝하지 않은 원본 모델이라 학습이 없다)
```bash
bash repro/train_baseline.sh
```
- 하는 일: 고정된 revision(`ebb281ec…`)의 Qwen3-VL-4B-Instruct 가중치만 내려받는다.

**두 모델 학습만** (위 두 명령을 차례로)
```bash
bash repro/train_all.sh
```

**우리 모델 평가** (약 3.2시간. 학습과 병합이 끝나 있어야 한다)
```bash
bash repro/eval_ours.sh
```
- 하는 일: judge 모델을 받고, 합친 모델로 MMMU validation 900문항을 seed 42, 43으로 평가한다.
- 결과: `results/dpo_dvmx1/run_00`, `run_01`(`summary.json`, `final_predictions.jsonl`)
- 학습·병합 결과가 없으면 먼저 `bash repro/train_ours.sh`를 실행하라고 안내하고 멈춘다.

**baseline 평가** (약 7~11시간(추정). baseline은 반복 루프가 많아 훨씬 오래 걸린다)
```bash
bash repro/eval_baseline.sh
```
- 하는 일: 같은 조건(프롬프트, sampling, 최대 32,768토큰, judge)으로 baseline을 평가한다.
- 결과: `results/base_130/run_00`, `run_01`

**두 모델 평가만** (위 두 명령 + 비교, 우리 모델의 학습과 병합이 끝나 있어야 한다)
```bash
bash repro/eval_all.sh
```

**결과 비교와 판정** (몇 분, GPU 불필요)
```bash
bash repro/report.sh
```
- 하는 일: 두 모델의 정확도 요약, 전체와 Music의 차이와 문항 단위 paired bootstrap 95% 신뢰구간, 그리고 이번 결과가 ① 전체와 Music이 모두 baseline보다 높은지(과제 목표) ② 문서의 값과 노이즈 범위에서 같은지를 출력한다.

| 하고 싶은 것 | 명령 | 걸리는 시간 |
|---|---|---|
| 우리 모델 학습 | `bash repro/train_ours.sh` | 약 2.5시간 + 내려받기 |
| 우리 모델 평가 | `bash repro/eval_ours.sh` | 약 3.2시간 |
| baseline 평가 | `bash repro/eval_baseline.sh` | 약 7~11시간(추정) |
| 두 모델 학습만 | `bash repro/train_all.sh` | 약 2.5시간 |
| 두 모델 평가만 | `bash repro/eval_all.sh` | 약 10~14시간(추정) |
| 학습 + 평가 한 번에 | `bash repro/run_all.sh` | 약 13~17시간(추정) |

- **baseline은 학습하지 않는다.** baseline은 파인튜닝 전의 원본 모델(`Qwen/Qwen3-VL-4B-Instruct`, 고정 revision)이다. `train_baseline.sh`는 가중치를 내려받는 일만 한다.
- **MMMU-Pro와 MMMU test도 평가하려면** 평가 명령 앞에 `EXTRA=1`을 붙인다(예: `EXTRA=1 bash repro/eval_ours.sh`). 시간이 매우 오래 걸린다(우리 모델 MMMU test 약 20시간(추정), baseline은 이번에 약 85시간 걸렸다. 시작과 종료 시각에서 중간 중단을 뺀 근사값이다).
- 끊겨도 **같은 명령을 다시 실행하면** 끝난 단계와 문항은 건너뛰고 이어서 한다. `DRYRUN=1`을 앞에 붙이면 실행하지 않고 어떤 명령이 돌지만 보여 준다. 환경만 먼저 만들려면 `bash repro/setup_env.sh`.
- **기대 결과**: baseline 61.56%, 우리 모델 65.89%, Music 18.3% → 43.3%(MMMU validation, 위 결과 요약). `report.sh`가 이번 결과를 이 값과 비교해 ① 전체와 Music이 모두 baseline보다 높은지(과제 목표) ② 문서의 값과 노이즈 범위에서 같은지를 판정한다. 학습은 GPU 연산 순서 때문에 비트 단위로 같지 않아 점수가 조금 다를 수 있다.
- 과제 1 보고서의 baseline 점수(62.56%)와 위 61.56%가 다른 것은 환경이 달라서다. 과제 2의 비교는 모든 모델을 같은 환경(CUDA 13)에서 다시 잰 값이다.

단계별 명령과 확인용 해시, 문제 해결은 [`final_submission/REPRODUCE.md`](final_submission/REPRODUCE.md), 모든 스크립트의 설명은 [`final_submission/README.md`](final_submission/README.md)의 "재현 명령어 모음"에 있다.

**과제 1의 baseline 평가 코드**(제출 당시의 원본 파이프라인)는 [`baseline/`](baseline/)에 그대로 있다. 실행하려면 `cd baseline && pip install -r requirements.txt && export HF_TOKEN=... && bash scripts/run_mmmu_eval.sh --model_path Qwen/Qwen3-VL-4B-Instruct --model_revision ebb281ec70b05090aa6165b016eac8ec08e71b17 --data_root <MMMU 데이터 디렉터리> --output_dir ./results/baseline_mmmu_pro_cot`(자세한 설명은 [`baseline/README_mmmu_eval.md`](baseline/README_mmmu_eval.md)). 과제 2의 평가(위 `repro/`)는 이 파이프라인을 CUDA 13 환경에서 같은 설정으로 다시 돌리는 것이다.

## 실험 하나하나가 어디에 있나
SSMR(GRPO), DeepVision(RFT, DPO), MusiXQA(DPO, GRPO) 실험의 코드, 문서, 데이터, 결과 위치는 [`final_submission/EXPERIMENTS.md`](final_submission/EXPERIMENTS.md)에 정리했다. 실험을 한 이유와 원인 분석은 [`final_submission/report/실험_정리.md`](final_submission/report/실험_정리.md).

## 브랜치
최종 결과는 모두 기본 브랜치(`main`)에 있다. 아래는 개발 이력이다.
- `ssmr`, `musixqa`, `musixqa-mcq-a`: 파인튜닝 개발 브랜치. 최종 코드는 `final_submission/code/`에 모아 두었다.
- `qwen-mmmu-62-44`(처음 평가한 GitHub 원본 스크립트와 응답), `baseline_final`(`baseline/`로 옮기기 전 구조의 파이프라인 스냅샷), `music_reading`, `music_resolution`, `music_theory`: 초기 실험과 팀원 작업.
