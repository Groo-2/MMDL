"""진행 중인 평가의 중간 정확도 (judge 이전). 읽기만 하므로 돌고 있는 평가에 영향이 없다.

  python lab/partial_accuracy.py                       # base의 MMMU test 진행분과 우리 모델을 같은 문항끼리 비교
  python lab/partial_accuracy.py --benchmark mmmu_pro_vision

base가 정상 응답을 낸 문항만 비교한다(요청 오류로 남은 문항은 재시도 전이라 제외). 정확도는 Answer 줄 규칙 파서만 쓴 값이라
Answer 줄이 없는 응답(잘림 등)은 오답으로 세는 하한이다. 보고서의 점수는 judge와 채점이 끝난 summary.json의 값만 쓴다.
"""

import argparse
import collections
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE / "mmmu_eval"))
from parsing import is_correct, rule_parse  # noqa: E402


def latest_predictions(path):
    """문항별 마지막 기록. 쓰는 중인 반쪽 줄은 건너뛴다."""
    latest = {}
    for line in Path(path).open(encoding="utf-8"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        latest[r["id"]] = r
    return latest


def compare(base_latest, ours_final):
    """과목별 [문항, base규칙정답, 우리규칙정답, 우리최종정답, base잘림, 우리잘림, base규칙파싱]과 base 오류 수."""
    stats = collections.defaultdict(lambda: [0] * 7)
    errors = 0
    for i, r in base_latest.items():
        if r["finish_reason"] == "error":
            errors += 1
            continue
        o = ours_final.get(i)
        if o is None:
            continue
        s = stats[r["subject"]]
        pred = rule_parse(r)
        s[0] += 1
        s[1] += bool(is_correct(r, pred))
        s[2] += bool(o["rule_correct"])
        s[3] += bool(o["correct"])
        s[4] += r["finish_reason"] == "length"
        s[5] += o["finish_reason"] == "length"
        s[6] += pred is not None
    return stats, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", default="mmmu_test")
    parser.add_argument("--base", default="base_130")
    parser.add_argument("--ours", default="dpo_dvmx1")
    parser.add_argument("--results", default=str(CODE / "results"))
    args = parser.parse_args()

    root = Path(args.results)
    base_latest = latest_predictions(root / args.base / args.benchmark / "run_00" / "predictions.jsonl")
    ours_final = {}
    for line in (root / args.ours / args.benchmark / "run_00" / "final_predictions.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        ours_final[r["id"]] = r

    stats, errors = compare(base_latest, ours_final)
    print(f"{'과목':36}{'문항':>5}{'base규칙':>9}{'우리규칙':>9}{'차이':>8}{'base잘림':>9}{'우리잘림':>9}")
    total = [0] * 7
    for k in sorted(stats):
        s = stats[k]
        total = [a + b for a, b in zip(total, s)]
        print(f"{k:36}{s[0]:5}{s[1] / s[0] * 100:8.1f}%{s[2] / s[0] * 100:8.1f}%{(s[2] - s[1]) / s[0] * 100:+7.1f}%p{s[4]:9}{s[5]:9}")
    n = total[0]
    if not n:
        print("비교할 문항이 없다.")
        return 1
    print(f"\n오류로 남아 제외한 문항 {errors}개(재시도 대기). 비교 문항 {n:,}개 (base가 정상 응답을 낸 문항, 우리 모델은 같은 문항)")
    print(f"base 규칙 정확도  {total[1]:,}/{n:,} = {total[1] / n * 100:.2f}%   (Answer 줄로 읽힌 것만 정답으로 센 하한, judge 전)")
    print(f"우리 규칙 정확도  {total[2]:,}/{n:,} = {total[2] / n * 100:.2f}%   (같은 규칙, 같은 문항)")
    print(f"규칙끼리 차이     {(total[2] - total[1]) / n * 100:+.2f}%p")
    print(f"참고: 우리 모델 최종(judge 포함) {total[3]:,}/{n:,} = {total[3] / n * 100:.2f}%  → 규칙에서 최종으로 보정 {(total[3] - total[2]) / n * 100:+.2f}%p")
    print(f"잘림: base {total[4]} / 우리 {total[5]}, base의 Answer 줄 파싱 {total[6] / n * 100:.1f}%")
    print("중간 비교이며 보고서의 점수가 아니다. 점수는 평가가 끝난 뒤 summary.json의 값을 쓴다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
