"""재현 결과 판정: 다시 만든 모델의 MMMU validation 점수가 문서의 수치와 같은지, 과제 목표를 달성하는지 출력한다.

  python lab/repro_report.py                                   # results/base_130 와 results/dpo_dvmx1 (repro/ 스크립트의 기본 경로)
  python lab/repro_report.py --base results/base_130 --model results/dpo_dvmx1

판정은 두 가지다.
  1) 과제 목표: 전체 정확도와 Music이 모두 base보다 높은가 (전체는 문항 단위 paired bootstrap 95% 구간의 하한이 0보다 큰가도 본다)
  2) 문서와의 일치: 문서에 적힌 수치(README의 결과 표)와 노이즈 범위 안에서 같은가
     허용 범위는 경험값이다. base는 seed와 환경에 따라 61.6~62.8%로 나왔고(±1.3%p), 같은 설정으로 다시 학습한
     첫 DPO 모델의 두 결과는 0.83%p 차이였다. 그래서 base ±1.5%p, 제출 모델 ±2.0%p를 같은 수치로 본다.
점수는 두 seed(42, 43) 평균이고 문항 단위로 짝지어 비교한다. 학습은 GPU 연산 순서 때문에 비트 단위로 같지 않아서 점수가 조금 다를 수 있다.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarize_runs as S  # noqa: E402

# 문서(final_submission/README.md 결과 표)의 값. MMMU validation 900문항, seed 42·43 평균, CUDA 13 환경.
DOCUMENTED = {"base": 61.56, "model": 65.89, "base_music": 18.3, "model_music": 43.3, "diff": 4.33, "diff_ci": (2.44, 6.22)}
TOL_BASE = 1.5      # %p
TOL_MODEL = 2.0     # %p


def accuracy(root, subject=None):
    """run 폴더들의 평균 정확도(%)와 run 수."""

    dirs = S.run_dirs(root)

    if not dirs:
        raise SystemExit(f"{root}에 끝난 run이 없다 (final_predictions.jsonl이 없다). 평가를 먼저 끝내세요.")

    values = []
    for d in dirs:
        rows = S.load_run(d)
        if subject:
            rows = [r for r in rows if r["subject"] == subject]
        values.append(sum(bool(r["correct"]) for r in rows) / len(rows) * 100)

    return float(np.mean(values)), len(dirs)


def paired(base_root, model_root, subject=None):
    base, _ = S.question_means(base_root, subject)
    model, _ = S.question_means(model_root, subject)
    ids = sorted(set(base) & set(model))
    return S.paired_bootstrap([base[i] for i in ids], [model[i] for i in ids]), len(ids)


def judge(base, model, base_music, model_music, ci_low):
    """(목표 달성, 문서와 일치, 전체 차이가 유의) 판정."""

    goal = model > base and model_music > base_music
    same = abs(base - DOCUMENTED["base"]) <= TOL_BASE and abs(model - DOCUMENTED["model"]) <= TOL_MODEL
    return goal, same, ci_low > 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="results/base_130")
    parser.add_argument("--model", default="results/dpo_dvmx1")
    args = parser.parse_args()

    base, n_base = accuracy(args.base)
    model, n_model = accuracy(args.model)
    base_music, _ = accuracy(args.base, "Music")
    model_music, _ = accuracy(args.model, "Music")
    (diff, lo, hi), n = paired(args.base, args.model)
    (mdiff, mlo, mhi), _ = paired(args.base, args.model, "Music")
    goal, same, significant = judge(base, model, base_music, model_music, lo * 100)

    d = DOCUMENTED
    print("=" * 78)
    print(f"재현 결과 (MMMU validation {n}문항, base {n_base}개 run, 모델 {n_model}개 run 평균)")
    print("=" * 78)
    print(f"{'':<22}{'이번 결과':>12}{'문서의 값':>12}")
    print(f"{'base 전체':<22}{base:>11.2f}%{d['base']:>11.2f}%")
    print(f"{'모델 전체':<22}{model:>11.2f}%{d['model']:>11.2f}%")
    print(f"{'base Music':<22}{base_music:>11.1f}%{d['base_music']:>11.1f}%")
    print(f"{'모델 Music':<22}{model_music:>11.1f}%{d['model_music']:>11.1f}%")
    print(f"{'전체 차이 (95% 구간)':<22}{diff * 100:>+8.2f}%p [{lo * 100:+.2f}, {hi * 100:+.2f}]   문서 {d['diff']:+.2f}%p [{d['diff_ci'][0]:+.2f}, {d['diff_ci'][1]:+.2f}]")
    print(f"{'Music 차이 (95% 구간)':<22}{mdiff * 100:>+8.1f}%p [{mlo * 100:+.1f}, {mhi * 100:+.1f}]")
    print("-" * 78)
    print(f"[{'통과' if goal else '실패'}] 과제 목표: 전체와 Music이 모두 base보다 높다"
          + ("" if goal else f"  (전체 {model - base:+.2f}%p, Music {model_music - base_music:+.1f}%p)"))
    print(f"[{'통과' if significant else '주의'}] 전체 차이의 95% 구간 하한이 0보다 크다"
          + ("" if significant else "  (구간이 0을 포함한다. 차이가 우연일 수 있다)"))
    print(f"[{'통과' if same else '다름'}] 문서의 수치와 노이즈 범위에서 같다 (base ±{TOL_BASE}%p, 모델 ±{TOL_MODEL}%p)"
          + ("" if same else "  (환경이나 학습 난수 때문일 수 있다. 위 값을 그대로 보고하세요)"))
    print("=" * 78)
    print("이 점수는 MMMU validation이고, 이득은 대부분 답을 끝내지 못하던 문항이 답을 내게 된 데서 온다(final_submission/README.md).")

    return 0 if goal else 1


if __name__ == "__main__":
    sys.exit(main())
