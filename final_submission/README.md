# 최종 제출: Qwen3-VL-4B-Instruct 파인튜닝 (과제 2)

baseline(과제 1)은 최상위 [`baseline/`](../baseline/)과 [`reports/mmmu_baseline.md`](../reports/mmmu_baseline.md)에 그대로 있다. 이 폴더는 **그 위에 한 파인튜닝의 최종 제출물**(코드, 결과 문서, 제출 모델 정보)이다.
**목표**: MMMU validation 전체 정확도가 base보다 높고 Music(30문항)도 base보다 높은 모델.

## 폴더 구성
| 경로 | 내용 |
|---|---|
| [`report/`](report/) | 결과 문서. [`실험_정리.md`](report/실험_정리.md)(실험별 이유, 벤치마크 선택 이유, 파라미터, 원인 분석, 학습 방식의 기본 개념, 한계), `figures/`(그림 12개: fig1~11은 validation 실험, fig12는 MMMU-Pro와 test 정확도로, 실습실의 평가 결과(`results/*/mmmu_*/run_00`)에서 따로 만들었고 `make_all.py`의 대상이 아니다), `tables/`·`table_images/`(표 11개를 md, csv, tex와 그림으로), `data/`, `scripts/`(`make_all.py`, `holdout_analysis.py`) |
| [`code/`](code/) | 학습·선별·평가 코드와 실행 문서. 아래 "코드" 절 참고 |
| [`code/repro/`](code/repro/) | **재현 스크립트**: 학습, 평가, 학습+평가를 한 번에 돌리는 명령어(아래 "재현 명령어 모음") |
| [`REPRODUCE.md`](REPRODUCE.md) | **재현 절차**(환경 → 데이터 → 학습 → 평가). 단계마다 해시와 기대값을 적었다 |
| [`EXPERIMENTS.md`](EXPERIMENTS.md) | **실험별 위치 색인**(SSMR, DeepVision, MusiXQA 각각의 코드, 문서, 데이터, 결과) |
| [`data/dpo/`](data/dpo/README.md) | **제출 모델의 학습 쌍**(DeepVision 1,897 + MusiXQA 1,052 = 2,949쌍)과 해시. 이미지는 제외 |

## 재현 명령어 모음 (`code/repro/`)
**모든 명령은 `final_submission/code/`에서 실행한다.** 머신에는 Linux x86_64, NVIDIA GPU와 드라이버(CUDA 12 이상), `git`, `curl`(또는 `wget`), 인터넷, 디스크 약 60GB, Hugging Face 토큰(`HF_TOKEN`, Llama-3.1-8B judge 사용 승인 필요)만 있으면 된다. **conda, 가상환경, 패키지, 모델, 데이터는 스크립트가 설치한다**(conda가 없으면 Miniconda를 `$HOME/miniconda3`에 설치, sudo 불필요). 모델 가중치는 저장소에 없으므로 **학습부터 다시 한다.** 데이터와 쌍 파일은 단계마다 SHA-256으로 확인한다.

### 1. 한 번에 실행: 환경 → 학습 → 평가 → 비교
```bash
git clone https://github.com/Groo-2/MMDL.git && cd MMDL/final_submission/code
export HF_TOKEN=<본인 토큰>              # 저장소와 로그에 남기지 않는다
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

**머신 점검과 환경만 먼저 만들기** (위 1단계)
```bash
bash repro/check_system.sh               # (선택) OS, GPU 드라이버, 디스크, 인터넷, 토큰 점검
bash repro/setup_env.sh                  # conda와 가상환경 두 개 만들기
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

**한 단계만 따로 실행하고 싶을 때**
```bash
bash repro/prepare_data.sh               # 데이터와 학습 쌍 준비만 (GPU 불필요). 단계마다 SHA-256 확인
bash repro/download_models.sh base       # Qwen3-VL-4B-Instruct만 내려받기 (judge만: judge, 둘 다: 인자 없이)
```

| 하고 싶은 것 | 명령 | 걸리는 시간 |
|---|---|---|
| 우리 모델 학습 | `bash repro/train_ours.sh` | 약 2.5시간 + 내려받기 |
| 우리 모델 평가 | `bash repro/eval_ours.sh` | 약 3.2시간 |
| baseline 평가 | `bash repro/eval_baseline.sh` | 약 7~11시간(추정) |
| 두 모델 학습만 | `bash repro/train_all.sh` | 약 2.5시간 |
| 두 모델 평가만 | `bash repro/eval_all.sh` | 약 10~14시간(추정) |
| 학습 + 평가 한 번에 | `bash repro/run_all.sh` | 약 13~17시간(추정) |

### 옵션
- **MMMU-Pro와 MMMU test도 평가하려면** 평가 스크립트 앞에 `EXTRA=1`을 붙인다(예: `EXTRA=1 bash repro/eval_ours.sh`, `EXTRA=1 bash repro/run_all.sh`). 기본값은 validation만이다.
- 끊겨도 **같은 명령을 다시 실행하면** 끝난 단계와 끝난 문항은 건너뛰고 이어서 한다. 어떤 명령이 실행될지만 보려면 `DRYRUN=1`을 앞에 붙인다.
- conda 없이 지금 python 환경을 그대로 쓰려면 `SKIP_CONDA=1`, 환경 이름은 `TRAIN_ENV`, `EVAL_ENV`로 바꾼다.
- 결과는 `results/dpo_dvmx1/`(우리 모델)와 `results/base_130/`(baseline)에 쌓인다. validation은 `run_00`, `run_01`(seed 42, 43), 그 외 벤치마크는 `<벤치마크>/run_NN`.

**걸리는 시간.** 측정값: 우리 모델 DPO 학습 8,321초(약 2.3시간), 우리 모델 validation 평가 한 seed 약 1.6시간, 우리 모델 MMMU-Pro standard10 약 3.7시간, base는 같은 standard10에 약 12.5시간. 나머지는 이 값에서 환산한 **추정**이다: `run_all.sh`(학습 + validation 평가)는 내려받기를 빼고 약 13~17시간, `EXTRA=1`의 MMMU test는 우리 모델 약 20시간(추정), base는 이번에 약 85시간 걸렸다(시작과 종료 시각에서 중간 중단을 뺀 근사값. base는 32,768토큰까지 도는 반복이 많다). 우리 모델이 훨씬 빠른 이유가 곧 이득의 출처다(아래 결과 해석).

**스크립트가 부르는 원래 명령.** 스크립트 없이 단계별로 직접 실행하려면 [`REPRODUCE.md`](REPRODUCE.md) 2~7절의 명령을 쓴다. 스크립트와 1:1로 대응한다.

| 스크립트 | REPRODUCE.md | 핵심 명령 |
|---|---|---|
| `check_system.sh`, `setup_env.sh` | 2절 | `FORCE_PLAN=cu129 CONDA_ENV=mmdl bash lab/setup_env.sh`, `FORCE_PLAN=cu130 CONDA_ENV=mmdl130 bash lab/setup_env.sh` |
| `prepare_data.sh` | 3, 5절 | `music_ft/build_general.py`, MusiXQA 릴리스 내려받기, `music_ft/mix_dpo.py` |
| `download_models.sh` | 6절 | `huggingface_hub.snapshot_download`(Qwen, Llama judge, 고정 revision) |
| `train_ours.sh` | 5, 6절 | `music_ft/train_dpo.py`, `music_ft/merge_lora.py` |
| `eval_ours.sh`, `eval_baseline.sh` | 6, 8절 | `lab/eval_queue.py <태그>=<모델>:<run수>` |
| `report.sh` | 6, 7절 | `lab/summarize_runs.py summary·compare`, `lab/repro_report.py`, `lab/pro_origin_split.py` |

**기대 결과**는 아래 결과 표의 제출 모델 행이다. `report.sh`가 이번 결과를 문서의 값(base 61.56%, 제출 모델 65.89%, Music 18.3% → 43.3%)과 비교해 세 가지를 판정한다: ① 전체와 Music이 모두 base보다 높은가(과제 목표, 아니면 종료 코드 1), ② 전체 차이의 95% 구간 하한이 0보다 큰가, ③ 문서의 값과 노이즈 범위(base ±1.5%p, 제출 모델 ±2.0%p) 안에서 같은가. 학습은 GPU 연산 순서 때문에 비트 단위로 같지 않아서 ③이 "다름"으로 나와도 ①이 통과하면 재현으로 본다(같은 설정으로 다시 학습한 첫 DPO 모델의 두 결과는 0.83%p 차이였다).


## 제출 모델: DPO (DeepVision 수학 쌍 + MusiXQA 악보 쌍)

| 항목 | 값 |
|---|---|
| 기본 모델 | `Qwen/Qwen3-VL-4B-Instruct` @ `ebb281ec70b05090aa6165b016eac8ec08e71b17`, bf16 |
| 방법 | DPO(+좋은 응답 NLL 보조항), LoRA r=64 / α=128(LLM의 q,k,v,o,gate,up,down) |
| 학습 데이터 | DeepVision 쌍 1,897 + MusiXQA 쌍 1,052 = 2,949쌍 |
| 학습 | lr 5e-6 cosine, β 0.1, 누적 16쌍, 1에폭, 185스텝, 8,321초 |
| 어댑터 파일 | `adapter_model.safetensors` 528,557,816바이트(fp32, 텐서 504개) |
| **어댑터 SHA-256** | `4492c406fe29110a3c7b219890ee80d50bf1981b82956cedea27a00887acd131` |
| 합친 모델(bf16) | `model.safetensors` 8,875,719,408바이트, SHA-256 `358d4a085d91b671aa063947183ea99f9b5968ed523ccc79bf8f2615e0df087b` |

가중치는 이 저장소에 올리지 않는다. **저장소의 코드와 쌍 파일만으로 학습부터 평가까지 다시 할 수 있다**([`REPRODUCE.md`](REPRODUCE.md)). 위 해시는 다시 학습한 어댑터와 비교하는 기준이다(GPU 연산 순서 때문에 해시가 같지 않을 수 있고, 점수가 노이즈 범위에서 같은지로 확인한다).

## 결과 (MMMU validation 900문항, cu130 환경에서 모든 모델을 같은 조건으로 측정, seed 42·43)

| 모델 | 전체 Avg@2 | base 대비 (95% 신뢰구간) | Music Avg@2 | base 대비 Music |
|---|---|---|---|---|
| base | 61.56% | - | 18.3% | - |
| MusiXQA GRPO (팀원) | 64.33% | +2.78%p [+0.67, +4.89] | 33.3% | +15.0%p [+5.0, +26.7] |
| DPO (DeepVision) | 65.17% | +3.61%p [+1.72, +5.50] | 31.7% | +13.3%p [-1.7, +30.0] |
| **DPO (DeepVision+MusiXQA, 제출)** | **65.89%** | **+4.33%p [+2.44, +6.22]** | **43.3%** | **+25.0%p [+10.0, +40.0]** |

신뢰구간은 문항 단위 paired bootstrap(10,000회). 모든 모델의 요청 오류는 0이다.

![MMMU validation 정확도(전체, Music)](report/figures/fig1_main_results.png)

**해석상 주의**
- 세 모델끼리의 전체 점수 차이(최대 1.6%p)는 통계적으로 구분되지 않는다. 제출 모델이 가장 높지만 "더 낫다"고 단정할 수 없다.
- 이득은 거의 전부 base가 32,768토큰 안에 끝내지 못하던 문항(루프)이 답을 내게 된 데서 온다. 끝내는 문항의 정확도는 그대로여서 **새 지식이 늘었다는 증거는 없다.** 악보 홀드아웃에서 base와 모델이 둘 다 끝낸 문항만 비교해도 MusiXQA 학습 모델의 정확도 변화는 −1.0%p [−3.5, +1.2]로 0과 구분되지 않는다(`report/tables/table10_*`). 다만 가장 중요한 PitchReading은 base가 거의 끝내지 못해 비교할 수 없다.
- 여러 후보를 MMMU validation으로 비교하고 가장 높은 것을 골랐으므로 선택 편향이 있다. 선택에 쓰지 않은 MMMU test와 MMMU-Pro로 확인한 결과는 아래 "추가 평가"에 있다.
- Music은 30문항이라 오차가 크다.

## 코드 (`code/`)
**모든 명령은 `final_submission/code/`에서 실행한다**(코드가 이 폴더를 저장소 루트로 가정한다). 이 코드는 `ssmr` 브랜치의 최신본과 같다.

| 경로 | 역할 |
|---|---|
| `repro/` | 한 번에 재현하는 스크립트(`check_system.sh`, `setup_env.sh`, `train_ours.sh`, `train_baseline.sh`, `eval_ours.sh`, `eval_baseline.sh`, `train_all.sh`, `eval_all.sh`, `run_all.sh`, `report.sh`) |
| `mmmu_eval/` | 동결된 MMMU 평가(프롬프트, 파서, judge). 모든 결과가 이 코드로 측정됐다 |
| `lab/` | 평가 실행(`eval_repeat.py`, `eval_holdout.py`, `eval_queue.py`), 환경 설치와 점검(`setup_env.sh`, `env_triage.py`), 요약과 신뢰구간(`summarize_runs.py`), 중단 복구(`jsonl_repair.py`, `status.py`), 테스트(`test_lab.py`) |
| `music_ft/` | 데이터 변환·중복 제거(`build_general.py`, `build_musixqa.py`, `build_musixqa_recipe.py`, `dedupe.py`), 응답 선별(`select_ssmr.py`), 쌍 구성(`build_dpo.py`), 학습(`train_dpo.py`, `train_grpo.py`, `train_rft.py`), 어댑터 병합(`merge_lora.py`) |
| `reports/` | 이전 실험(GRPO, DPO 첫 모델)의 상세 보고서 |
| `requirements.txt`, `scripts/` | baseline 평가 의존성과 진입 스크립트 |

**제출 모델을 다시 만드는 순서** (데이터 내려받기, 해시 확인, 기대값까지 적은 상세 절차는 [`REPRODUCE.md`](REPRODUCE.md))
```bash
cd final_submission/code
FORCE_PLAN=cu129 CONDA_ENV=<env> bash lab/setup_env.sh                 # 환경(학습·선별은 cu129 환경에서 했다)
# 1) DeepVision 쌍: 변환 -> 중복 제거 -> base로 문항당 8번 풀이 -> 쌍 (README: report/실험_정리.md E5)
python music_ft/build_general.py --parquet <math-77k.parquet> --out-dir data/general/dv_pool --pool-size 12000
python music_ft/dedupe.py --data-dir data/general/dv_pool --subjects all --names train
python music_ft/select_ssmr.py --data-dir data/general/dv_pool --train-file train.dedup.jsonl --pool-size 6000 --max-images 1 --save-samples --start-server
python music_ft/build_dpo.py --source dv,data/general/dv_pool,train.dedup.jsonl --out data/dpo/dpo_dv.jsonl
# 2) MusiXQA 쌍: 릴리스 musixqa-mcq-pilot20-v1을 data/musixqa에 풀고 유형별로 선별 후 쌍
python music_ft/select_ssmr.py --data-dir data/musixqa --train-file train_recipe.reviewed.jsonl --pool-size 3200 --max-images 1 --save-samples --samples-only --start-server
python music_ft/build_dpo.py --source mx,data/musixqa,train_recipe.reviewed.jsonl --out data/dpo/dpo_mx.jsonl
# 3) 두 쌍 파일을 섞어서(이어 붙인 뒤 seed 42로 셔플) 학습, 병합, 평가
python music_ft/mix_dpo.py --inputs data/dpo/dpo_dv.jsonl data/dpo/dpo_mx.jsonl --out data/dpo/dpo_dv_mx.jsonl
python music_ft/train_dpo.py --data data/dpo/dpo_dv_mx.jsonl --output-dir results/dpo_dvmx1 --epochs 1 --save-steps 20 --save-total-limit 3 --resume
python music_ft/merge_lora.py --lora results/dpo_dvmx1/final_lora --out results/dpo_dvmx1/merged --low-memory
python lab/eval_queue.py dpo_dvmx1=results/dpo_dvmx1/merged:2          # MMMU 900문항 x seed 42, 43 (CUDA 13 환경 mmdl130)
```
- 샘플링 결과라 쌍을 새로 만들면 학습에 쓴 쌍과 같지 않다. **정확한 재현에는 학습에 쓴 쌍 파일이 필요하다.** 학습에 쓴 파일의 해시:

  | 파일 | 쌍 수 | SHA-256 |
  |---|---|---|
  | `dpo_dv.jsonl` (DeepVision 쌍) | 1,897 | `b2419a08c1228bfc626e5d5daa6ad22d5a98ea85c812f679a42d68327ac6ac25` |
  | `dpo_mx.jsonl` (MusiXQA 쌍) | 1,052 | `d0937312c0c3898cf35fa8789706ec2989e8612601e26ce6f5d7c2779563e5da` |
  | `dpo_dv_mx.jsonl` (섞은 학습 파일) | 2,949 | `a1b386dd6ff753383b26b5c83a1edba03b9b3e54594da26ae298e2d2c233b147` |

  `mix_dpo.py`는 위 두 입력 파일(`final_submission/data/dpo/`에 포함)에서 학습에 쓴 섞은 파일과 **바이트 단위로 같은 파일**을 만든다. 나쁜 응답 구성은 잘린 응답 2,032 / 틀린 응답 917.
- 학습 로직은 첫 DPO 모델의 코드(태그 `dpo_dv1-code`)와 같고, 이후 추가된 것은 중단 복구(불완전 체크포인트 건너뛰기, 이어쓰기 전 깨진 줄 복구)뿐이다.
- 코드 테스트: `python -m unittest lab.test_lab` (GPU 불필요, 79개. 환경에 따라 일부는 건너뛴다). MMMU test와 MMMU-Pro 평가 코드의 테스트는 `python -m unittest lab.test_extra_eval`(20개), 재현 스크립트와 판정의 테스트는 `python -m unittest lab.test_repro`(33개).
- 환경 설치와 점검 절차는 `lab/RUNBOOK_resume.md`, `lab/README_lab.md`, `lab/RUNBOOK_실습실_명령어.md`.

## 가중치가 있을 때 평가만 다시 돌리기
```bash
cd final_submission/code
sha256sum <merged 폴더>/model.safetensors        # 358d4a085d91b671aa063947183ea99f9b5968ed523ccc79bf8f2615e0df087b 이어야 한다
export HF_TOKEN=<본인 토큰>                       # Llama-3.1-8B judge 접근용. 토큰을 저장소나 로그에 남기지 않는다
python lab/eval_queue.py dpo_dvmx1=<merged 폴더>:2   # 형식은 태그=모델:run수. MMMU validation 900문항, seed 42와 43. 결과는 results/dpo_dvmx1/run_00, run_01
python lab/summarize_runs.py summary results/dpo_dvmx1
# base(원본 모델 Qwen/Qwen3-VL-4B-Instruct@ebb281ec...:2)도 같은 방식으로 평가한 뒤 비교하면 문항 단위 paired bootstrap 95% 신뢰구간이 나온다
python lab/summarize_runs.py compare results/<base 태그> results/dpo_dvmx1
```
기대 결과(CUDA 13 환경)는 위 결과 표의 제출 모델 행이다(전체 65.89%, Music 43.3%). 응답은 샘플링(T 0.7)이라 점수가 문항 단위로 약 12~14% 다르게 나올 수 있고, 두 seed 평균 기준으로 비교한다.

## 추가 평가: MMMU-Pro, MMMU test (seed 42 한 번)
MMMU validation으로 고른 제출 모델을 선택에 쓰지 않은 데이터로도 확인했다. 평가 방식(프롬프트, sampling, 파서, Llama judge, 최대 32,768토큰)은 validation과 같고 바뀐 것은 데이터와 vision 프롬프트(MMMU-Pro 공식 `cot.vision`)뿐이다. 점수는 **전체 문항 평균(micro)** 이다. 평가 방법은 [`REPRODUCE.md`](REPRODUCE.md) 8절, 데이터와 revision은 `code/mmmu_eval/benchmarks.py`.

| 평가 | 문항 수 | baseline | 우리 모델 | 차이 (95% 구간) |
|---|---|---|---|---|
| MMMU-Pro standard (10지선다) | 1,730 | 899 (51.97%) | 934 (**53.99%**) | +2.02%p [+0.00, +4.10] |
| MMMU-Pro vision | 1,730 | 845 (48.84%) | 897 (**51.85%**) | +3.01%p [+1.04, +4.91] |
| MMMU test | 10,500 | 6,323 (60.22%) | 6,838 (**65.12%**) | +4.90%p [+4.13, +5.70] |

![MMMU-Pro, MMMU test 정확도](report/figures/fig12_pro_test_accuracy.png)

괄호 앞 숫자는 맞힌 문항 수이다. 구간은 문항 단위 paired bootstrap(10,000회)이다. 공식 MMMU-Pro 점수는 standard(10)와 vision의 평균이며, 이 표는 두 설정을 따로 적었다.

| 항목 (seed 42) | Pro standard | | Pro vision | | MMMU test | |
|---|---|---|---|---|---|---|
| | baseline | 우리 모델 | baseline | 우리 모델 | baseline | 우리 모델 |
| 32,768토큰에서 잘린 문항 | 200 | 25 | 209 | 34 | 1,333 | 183 |
| 요청 오류(오답 처리) | 0 | 0 | 14 | 0 | 23 | 0 |

**해석과 한계**
- 두 Pro 설정과 validation에서 우리 모델이 baseline보다 높았고, 잘린 문항이 baseline은 11.6~12.1%, 우리 모델은 1.4~2.0%로 줄었다. validation과 같은 패턴이라 **이득의 상당 부분은 끝맺음에서 온다**고 본다. 새 지식이 늘었다는 증거는 이 평가로도 확인하지 못했다.
- **standard(10지선다)의 차이는 구간 하한이 0.00**이라 이 한 번의 결과만으로는 유의하다고 단정하지 않는다.
- **MMMU-Pro 1,730문항 중 577문항은 MMMU validation에서 온 문항**(id가 `validation_`)이라 모델 선택에 쓴 데이터다. 선택과 무관한 것은 `test_` 출신 1,153문항이다. 그 문항만 보면 우리 모델이 standard 635/1,153(55.1%) 대 608(52.7%), vision 604/1,153(52.4%) 대 572(49.6%)로 같은 방향이다(구간은 계산하지 않았다). `code/lab/pro_origin_split.py`가 출처별로 나눈다.
- **모든 결과가 seed 42 한 번**이다. 같은 모델도 seed만 바꾸면 문항별 정오가 약 12~14% 달라지는데, 위 구간은 문항 표본의 불확실성만 반영하고 seed 변동은 반영하지 못한다. seed 43은 사용 가능한 GPU 시간이 모자라 돌리지 못했다.
- **MMMU test는 선택에 쓰지 않은 데이터**여서 가장 강한 근거이며, 차이(+4.90%p)가 validation의 +4.33%p와 같은 크기이고 구간이 0을 포함하지 않는다. 과목별로는 Music이 20.7% → 34.1%(+13.5%p, [+8.4, +18.6])로 올랐다. validation Music의 +25.0%p는 30문항이라 오차가 컸고, 334문항으로 잰 이 값이 더 믿을 만한 크기다.
- 요청 오류는 base의 MMMU-Pro vision 14건과 MMMU test 23건이다. 모두 응답이 시간 제한(3,600초)을 넘긴 `ReadTimeout`이고 Materials와 Music(vision 14건), Architecture_and_Engineering 2, Energy_and_Power 1, Materials 3, Mechanical_Engineering 4, Music 13(test 23건)처럼 base가 반복 루프에 잘 빠지는 과목의 문항이어서, 끝까지 갔어도 잘렸을 가능성이 높다고 **추정**한다(로그로 확인한 것은 아님). 오답으로 처리했고 다시 시도하지 않았다. 이 문항이 전부 정답이었다고 가정해도 점수 영향은 test 최대 +0.22%p(23/10,500), vision 최대 +0.81%p(14/1,730)이다.
- 채점은 validation과 같은 방식(Answer 줄 → Llama judge → 오답, 무작위 추측 없음)이라 공식 평가 코드의 점수와 다를 수 있다. 두 모델은 같은 방식으로 비교했다.

## 재현할 수 있는 범위와 한계
- 코드, 쌍·선별 결과, 평가 결과, 해시는 제출물에 포함되거나 위 문서에 적혀 있다. 모델 가중치는 과제 규칙에 따라 저장소에 올리지 않았다.
- 학습과 응답 선별은 CUDA 12.9(torch 2.13.0+cu129, transformers 5.19.0), 최종 MMMU 평가는 CUDA 13(torch 2.13.0, vLLM 0.27.1, transformers 5.22.2)에서 했다. 같은 모델을 두 환경에서 평가했을 때 정답 수가 거의 같았다(586 vs 586, 586 vs 587. 문항별 정오는 약 12% 달랐고 이는 같은 환경에서 seed만 바꾼 차이와 비슷하다. `report/figures/fig8_env_robustness`).
- MusiXQA 객관식 데이터는 `musixqa-mcq-pilot20-v1` 릴리스(MIT, 원본 puar-playground/MusiXQA)를 썼고, 학습과 hold-out은 겹치지 않는다. 주관식을 객관식으로 바꾸는 변환 코드(`music_ft/build_musixqa.py` 등, 작성자 choe, kwan sik)도 `code/`에 포함했다. 위 재현 순서는 변환이 끝난 릴리스를 입력으로 쓴다.
- 데이터 공개일 주의: SSMR-Bench(2025-09)와 MusiXQA(2025-07)는 Qwen3-VL-4B(2025-10)보다 앞서 공개되어 모델이 이미 봤을 수 있다. DeepVision(2026-02)은 이후다. MMMU validation과 test는 학습에 쓰지 않았고 모든 외부 데이터는 MMMU와 중복을 제거했다.
