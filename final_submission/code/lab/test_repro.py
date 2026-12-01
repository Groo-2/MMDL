"""repro/ 스크립트(한 번에 재현)와 lab/repro_report.py의 검증 테스트. GPU, 네트워크, conda 환경이 없어도 돈다.

  python -m unittest lab.test_repro -v     (code/ 에서)

보장하는 것
  - 스크립트에 박아 둔 해시와 revision이 코드·문서의 값과 같다 (복사 실수 방지)
  - 모든 스크립트의 bash 문법, DRYRUN=1일 때 아무것도 실행하지 않고 명령만 출력
  - 실행 순서: 데이터 -> 학습 -> 병합 -> 평가 -> 비교, 그리고 baseline에는 학습 명령이 없다
  - 명령 모음(학습만, 평가만, 모델별, 한 번에)이 서로 맞게 이어진다
  - repro_report의 판정(목표 달성, 문서와 일치)과 계산
보장하지 못하는 것: 실제 GPU 학습과 평가를 끝까지 돌린 결과(실습실에서 한다).
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE / "lab"))

import repro_report as RR  # noqa: E402

SCRIPTS = sorted((CODE / "repro").glob("*.sh"))
COMMON = (CODE / "repro" / "_common.sh").read_text(encoding="utf-8")
REPRODUCE_MD = (CODE.parent / "REPRODUCE.md").read_text(encoding="utf-8")


def const(name):
    return re.search(rf'^{name}="([^"]*)"', COMMON, re.M).group(1)


def dry(script, **env):
    full = dict(os.environ, DRYRUN="1", HF_TOKEN="x")
    full.update(env)
    out = subprocess.run(["bash", str(CODE / "repro" / script)], cwd=CODE, env=full, capture_output=True, text=True, timeout=60)
    return out.returncode, out.stdout + out.stderr


class Constants(unittest.TestCase):
    def test_hashes_match_reproduce_md(self):
        for name in ("SHA_DEEPVISION", "SHA_POOL", "SHA_MUSIXQA_ZIP", "SHA_PAIRS_DV", "SHA_PAIRS_MX", "SHA_PAIRS_MIXED"):
            self.assertIn(const(name), REPRODUCE_MD, name)

    def test_pairs_files_in_repo_have_those_hashes(self):
        import hashlib
        for name, f in (("SHA_PAIRS_DV", "dpo_dv.jsonl"), ("SHA_PAIRS_MX", "dpo_mx.jsonl")):
            self.assertEqual(hashlib.sha256((CODE.parent / "data" / "dpo" / f).read_bytes()).hexdigest(), const(name), f)

    def test_revisions_match_code(self):
        preflight = (CODE / "lab" / "preflight.py").read_text(encoding="utf-8")
        run_eval = (CODE / "mmmu_eval" / "run_mmmu_eval.py").read_text(encoding="utf-8")
        self.assertIn(f'JUDGE_REVISION = "{const("JUDGE_REV").split(" ")[0]}"', preflight)
        self.assertIn(f'MODEL_REVISION = "{const("BASE_REV")}"', run_eval)

    def test_musixqa_url_in_docs(self):
        self.assertIn(const("MUSIXQA_URL"), REPRODUCE_MD)


class Scripts(unittest.TestCase):
    def test_syntax(self):
        self.assertGreaterEqual(len(SCRIPTS), 11)
        for s in SCRIPTS:
            r = subprocess.run(["bash", "-n", str(s)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"{s.name}: {r.stderr}")

    def test_executable_scripts_have_shebang(self):
        for s in SCRIPTS:
            self.assertTrue(s.read_text(encoding="utf-8").startswith("#!/usr/bin/env bash"), s.name)

    def test_no_secret_in_scripts(self):
        for s in SCRIPTS:
            self.assertNotRegex(s.read_text(encoding="utf-8"), r"hf_[A-Za-z0-9]{20,}", s.name)

    def test_setup_env_uses_labs_conda_create(self):
        """실습실에서 실제로 쓴 환경 생성 명령(conda-forge, gcc/gxx 포함)과 같아야 한다."""
        rc, out = dry("setup_env.sh")
        self.assertEqual(rc, 0, out)
        want = "conda create -y -n {} -c conda-forge --override-channels python=3.12 pip tmux gcc_linux-64 gxx_linux-64"
        self.assertIn(want.format("mmdl"), out)
        self.assertIn(want.format("mmdl130"), out)
        self.assertIn("FORCE_PLAN=cu129 CONDA_ENV=mmdl", out)
        self.assertIn("FORCE_PLAN=cu130 CONDA_ENV=mmdl130", out)

    def test_dryrun_runs_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc, out = dry("train_ours.sh", HOME=tmp)
            self.assertEqual(rc, 0, out)
            self.assertFalse((CODE / "results" / "dpo_dvmx1").exists())


class Order(unittest.TestCase):
    def positions(self, text, needles):
        pos = []
        for n in needles:
            i = text.find(n)
            self.assertGreaterEqual(i, 0, f"출력에 없다: {n}\n{text[-1500:]}")
            pos.append(i)
        return pos

    def test_run_all_order(self):
        rc, out = dry("run_all.sh")
        self.assertEqual(rc, 0, out)
        p = self.positions(out, ["build_general.py", "mix_dpo.py", "train_dpo.py", "merge_lora.py",
                                 "eval_queue.py dpo_dvmx1=", "eval_queue.py base_130=", "repro_report.py"])
        self.assertEqual(p, sorted(p))

    def test_baseline_has_no_training(self):
        rc, out = dry("train_baseline.sh")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("train_dpo.py", out)
        self.assertIn("snapshot_download", out)
        self.assertIn(const("BASE_REV"), out)

    def test_train_ours_uses_training_env_and_known_flags(self):
        rc, out = dry("train_ours.sh")
        self.assertEqual(rc, 0, out)
        line = [l for l in out.splitlines() if "train_dpo.py" in l][0]
        self.assertIn("[conda:mmdl]", line)
        self.assertIn("--data data/dpo/dpo_dv_mx.jsonl", line)
        self.assertIn("--resume", line)
        # 인자가 train_dpo.py가 실제로 받는 이름인지
        source = (CODE / "music_ft" / "train_dpo.py").read_text(encoding="utf-8")
        for flag in re.findall(r"(--[a-z-]+)", line):
            self.assertIn(f'"{flag}"', source, flag)

    def test_train_all_is_both_trainings_only(self):
        rc, out = dry("train_all.sh")
        self.assertEqual(rc, 0, out)
        self.assertIn("train_dpo.py", out)
        self.assertNotIn("eval_queue.py", out)

    def test_eval_all_is_evals_only(self):
        rc, out = dry("eval_all.sh")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("train_dpo.py", out)
        self.assertNotIn("merge_lora.py", out)
        self.assertIn("eval_queue.py dpo_dvmx1=results/dpo_dvmx1/merged:2", out)
        self.assertIn(f"eval_queue.py base_130={const('BASE_REPO')}@{const('BASE_REV')}:2", out)

    def test_eval_uses_eval_env(self):
        rc, out = dry("eval_ours.sh")
        self.assertEqual(rc, 0, out)
        self.assertIn("[conda:mmdl130] python lab/eval_queue.py", out)

    def test_extra_adds_pro_and_test(self):
        rc, out = dry("eval_ours.sh", EXTRA="1")
        self.assertEqual(rc, 0, out)
        for b, n in (("mmmu_pro_standard10", 2), ("mmmu_pro_vision", 2), ("mmmu_test", 1)):
            self.assertIn(f"--benchmark {b} dpo_dvmx1=results/dpo_dvmx1/merged:{n}", out)
        rc, out = dry("eval_ours.sh")
        self.assertNotIn("--benchmark", out)

    def test_eval_queue_accepts_those_arguments(self):
        # 스크립트가 쓰는 인자 형태를 eval_queue가 실제로 해석하는지 (--dry-run, 서버 없이)
        r = subprocess.run([sys.executable, "lab/eval_queue.py", "--benchmark", "mmmu_test", "--dry-run",
                            f"x_tmp={const('BASE_REPO')}@{const('BASE_REV')}:1", "--results", tempfile.mkdtemp()],
                           cwd=CODE, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_missing_token_stops_real_run(self):
        env = {k: v for k, v in os.environ.items() if k != "HF_TOKEN"}
        env.update(SKIP_CONDA="1")
        # .env가 없을 때만 의미가 있는 확인
        if (CODE / ".env").exists():
            self.skipTest(".env가 있다")
        r = subprocess.run(["bash", "-c", "source repro/_common.sh; need_token"], cwd=CODE, env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn("HF_TOKEN", r.stderr)

    def test_hash_mismatch_stops(self):
        with tempfile.NamedTemporaryFile("w", delete=False) as f:
            f.write("x")
        r = subprocess.run(["bash", "-c", f'source repro/_common.sh; check_hash {f.name} {"0" * 64}'],
                           cwd=CODE, capture_output=True, text=True)
        os.unlink(f.name)
        self.assertEqual(r.returncode, 3)
        self.assertIn("해시 불일치", r.stderr)


def bash_in_repo(code, **env):
    full = dict(os.environ)
    full.update(env)
    r = subprocess.run(["bash", "-c", "source repro/_common.sh; " + code], cwd=CODE, env=full, capture_output=True, text=True, timeout=60)
    return r.returncode, r.stdout + r.stderr


class FromScratch(unittest.TestCase):
    """아무것도 없는 머신을 전제로 한다: conda도, 환경도, curl/unzip/시스템 python도 있다고 가정하지 않는다."""

    def test_no_hidden_assumptions_in_scripts(self):
        data = (CODE / "repro" / "prepare_data.sh").read_text(encoding="utf-8")
        code = "\n".join(l for l in data.splitlines() if not l.lstrip().startswith("#"))      # 주석은 제외하고 실제 명령만 본다
        for needle in ("unzip ", "curl ", "python3", "shasum"):
            self.assertNotIn(needle, code, needle)
        self.assertNotIn("python3", COMMON)          # 해시는 sha256sum, 다운로드는 curl 또는 wget, 파이썬은 환경 것

    def test_run_all_starts_from_nothing(self):
        rc, out = dry("run_all.sh", REPRO_ASSUME_NO_CONDA="1")
        self.assertEqual(rc, 0, out)
        p = [out.find(n) for n in ("시스템 점검", "Miniconda 설치", "conda create -y -n mmdl ", "conda create -y -n mmdl130 ",
                                   "build_general.py", "train_dpo.py", "merge_lora.py", "eval_queue.py dpo_dvmx1=")]
        self.assertTrue(all(i >= 0 for i in p), (p, out[-800:]))
        self.assertEqual(p, sorted(p))

    def test_data_step_needs_no_curl_or_unzip(self):
        rc, out = dry("prepare_data.sh")
        self.assertEqual(rc, 0, out)
        self.assertIn("urllib.request", out)
        self.assertIn("zipfile", out)

    def test_check_system_dryrun_and_real(self):
        rc, out = dry("check_system.sh")
        self.assertEqual(rc, 0, out)
        full = dict(os.environ, HF_TOKEN="x")
        full.pop("DRYRUN", None)
        r = subprocess.run(["bash", str(CODE / "repro" / "check_system.sh")], cwd=CODE, env=full, capture_output=True, text=True, timeout=60)
        if sys.platform != "linux":                 # 맥에서는 Linux x86_64가 아니라서 실패해야 한다
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
            self.assertIn("Linux x86_64가 필요하다", r.stdout)
            self.assertIn("nvidia-smi가 없다", r.stdout)

    def test_sha256_helper(self):
        with tempfile.NamedTemporaryFile("w", delete=False) as f:
            f.write("abc")
        rc, out = bash_in_repo(f'sha256_of {f.name}')
        os.unlink(f.name)
        self.assertEqual(out.strip(), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")

    def test_installs_miniconda_when_missing_with_fake_installer(self):
        with tempfile.TemporaryDirectory() as tmp:
            installer = Path(tmp) / "fake_installer.sh"
            installer.write_text('#!/bin/bash\n# 가짜 Miniconda 설치 파일: -b -p <디렉터리>\nd="$3"\nmkdir -p "$d/etc/profile.d" "$d/condabin"\n'
                                 'echo "" > "$d/etc/profile.d/conda.sh"\nprintf \'#!/bin/bash\\necho fake-conda\\n\' > "$d/condabin/conda"\nchmod +x "$d/condabin/conda"\n')
            target = Path(tmp) / "mc3"
            # conda가 없는 PATH에서 시작한다 (/usr/bin:/bin 에는 conda가 없다)
            rc, out = bash_in_repo("ensure_conda && command -v conda", PATH="/usr/bin:/bin", MINICONDA_URL=f"file://{installer}",
                                   MINICONDA_DIR=str(target), REPRO_ASSUME_NO_CONDA="0", HOME=tmp, DRYRUN="0")
            self.assertEqual(rc, 0, out)
            self.assertIn("Miniconda를", out)
            self.assertTrue((target / "condabin" / "conda").exists())

    def test_install_failure_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            installer = Path(tmp) / "bad.sh"
            installer.write_text("#!/bin/bash\nexit 1\n")
            rc, out = bash_in_repo("ensure_conda", PATH="/usr/bin:/bin", MINICONDA_URL=f"file://{installer}",
                                   MINICONDA_DIR=str(Path(tmp) / "mc3"), HOME=tmp, DRYRUN="0")
            self.assertEqual(rc, 2, out)
            self.assertIn("설치에 실패", out)

    def test_missing_env_is_created_not_assumed(self):
        """환경이 없으면 setup_env.sh를 부른다 (맥에서는 시스템 점검이 막아서 안내가 나온다)."""
        if sys.platform == "linux":
            self.skipTest("리눅스에서는 실제로 환경을 만들려 한다")
        rc, out = bash_in_repo("in_env no_such_env_for_test python -c 'print(1)'", TRAIN_ENV="no_such_env_for_test", DRYRUN="0", SKIP_CONDA="0")
        self.assertNotEqual(rc, 0)
        self.assertIn("가 없어서 만든다", out)


def write_run(root, run, rows):
    d = Path(root) / f"run_{run:02d}"
    d.mkdir(parents=True)
    with (d / "final_predictions.jsonl").open("w", encoding="utf-8") as f:
        for qid, subject, ok in rows:
            f.write(json.dumps({"id": qid, "subject": subject, "correct": ok}) + "\n")


class Report(unittest.TestCase):
    def make(self, base_ok, model_ok, n=60, music=10):
        """문항 n개(그중 Music music개). base_ok/model_ok는 문항 번호 -> 정답 여부 함수."""
        tmp = Path(tempfile.mkdtemp())
        for name, ok in (("base", base_ok), ("model", model_ok)):
            for run in (0, 1):
                rows = [(f"q{i}", "Music" if i < music else "Art", ok(i)) for i in range(n)]
                write_run(tmp / name, run, rows)
        return tmp / "base", tmp / "model"

    def test_accuracy_and_subject(self):
        base, _ = self.make(lambda i: i % 2 == 0, lambda i: True)
        acc, n = RR.accuracy(base)
        self.assertEqual(n, 2)
        self.assertAlmostEqual(acc, 50.0)
        self.assertAlmostEqual(RR.accuracy(base, "Music")[0], 50.0)

    def test_empty_results_message(self):
        with self.assertRaises(SystemExit) as cm:
            RR.accuracy(tempfile.mkdtemp())
        self.assertIn("끝난 run이 없다", str(cm.exception))

    def test_paired_difference(self):
        base, model = self.make(lambda i: i % 2 == 0, lambda i: True)
        (diff, lo, hi), n = RR.paired(base, model)
        self.assertEqual(n, 60)
        self.assertAlmostEqual(diff, 0.5)
        self.assertLessEqual(lo, diff)
        self.assertGreaterEqual(hi, diff)

    def test_judge(self):
        d = RR.DOCUMENTED
        goal, same, sig = RR.judge(d["base"], d["model"], d["base_music"], d["model_music"], 2.4)
        self.assertTrue(goal and same and sig)
        # 목표 실패: 전체는 올랐지만 Music이 안 올랐다
        goal, _, _ = RR.judge(d["base"], d["model"], 20.0, 20.0, 2.4)
        self.assertFalse(goal)
        # 문서와 크게 다름
        _, same, _ = RR.judge(d["base"], d["model"] + RR.TOL_MODEL + 0.5, 18.3, 43.3, 2.4)
        self.assertFalse(same)
        _, same, _ = RR.judge(d["base"] + RR.TOL_BASE + 0.5, d["model"], 18.3, 43.3, 2.4)
        self.assertFalse(same)
        # 구간이 0을 포함
        _, _, sig = RR.judge(d["base"], d["model"], 18.3, 43.3, -0.1)
        self.assertFalse(sig)

    def test_main_exit_code_and_output(self):
        base, model = self.make(lambda i: i % 2 == 0, lambda i: True)
        r = subprocess.run([sys.executable, "lab/repro_report.py", "--base", str(base), "--model", str(model)],
                           cwd=CODE, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("[통과] 과제 목표", r.stdout)
        self.assertIn("[다름] 문서의 수치", r.stdout)       # 합성 데이터는 문서 수치와 다르다
        # 모델이 base보다 낮으면 종료 코드 1
        r = subprocess.run([sys.executable, "lab/repro_report.py", "--base", str(model), "--model", str(base)],
                           cwd=CODE, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 1)
        self.assertIn("[실패] 과제 목표", r.stdout)

    def test_documented_values_match_readme(self):
        readme = (CODE.parent / "README.md").read_text(encoding="utf-8")
        for v in ("61.56", "65.89", "+4.33", "+2.44", "+6.22"):
            self.assertIn(v, readme)


if __name__ == "__main__":
    unittest.main()
