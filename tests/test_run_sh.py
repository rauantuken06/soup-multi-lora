"""run.sh restart loop (Phase 5 startup reliability), driven with a fake interpreter.

The fake ``PYTHON`` answers the model-download heredoc with a path and, for
``-m uvicorn``, exits with the next status from a script (3 = uvicorn's
startup-failure code). No real Python, network or GPU is involved.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")

FAKE = r"""#!/usr/bin/env bash
if [ "$1" = "-" ]; then cat >/dev/null; echo /fake/model; exit 0; fi
if [ "$1" = "-m" ] && [ "$2" = "uvicorn" ]; then
  n=$(cat "$STATE" 2>/dev/null || echo 0); n=$((n + 1)); echo "$n" > "$STATE"
  echo "uvicorn start $n SOUP_EXIT_ON_STARTUP_FAILURE=$SOUP_EXIT_ON_STARTUP_FAILURE deadline=$SOUP_STARTUP_DEADLINE_S"
  sleep "${FAKE_SLEEP:-0}"
  code=$(sed -n "${n}p" "$CODES"); exit "${code:-0}"
fi
exit 0
"""


def run(tmp_path: Path, codes: list[int], **env_extra) -> tuple[int, str, int]:
    fake = tmp_path / "fakepy"
    fake.write_text(FAKE, newline="\n")
    fake.chmod(0o755)
    (tmp_path / "codes").write_text("\n".join(map(str, codes)) + "\n", newline="\n")
    script = tmp_path / "run.sh"  # LF copy (a Windows checkout may have CRLF)
    script.write_text((ROOT / "run.sh").read_text().replace("\r\n", "\n"), newline="\n")
    env = dict(os.environ, PYTHON=fake.as_posix(), SOUP_SKIP_INSTALL="1", STATE=(tmp_path / "n").as_posix(),
               CODES=(tmp_path / "codes").as_posix(), **env_extra)
    p = subprocess.run([BASH, script.as_posix()], env=env, capture_output=True, text=True, timeout=120,
                       cwd=tmp_path)
    starts = int((tmp_path / "n").read_text()) if (tmp_path / "n").exists() else 0
    return p.returncode, p.stdout + p.stderr, starts


pytestmark = pytest.mark.skipif(BASH is None, reason="bash not installed (run.sh is executed on Kaggle with bash)")


def test_run_sh_is_valid_bash():
    assert subprocess.run([BASH, "-n", (ROOT / "run.sh").as_posix()]).returncode == 0


def test_a_startup_failure_is_retried_in_a_fresh_process(tmp_path):
    rc, out, starts = run(tmp_path, [3, 0])
    assert rc == 0 and starts == 2, out
    assert "SOUP_EXIT_ON_STARTUP_FAILURE=1" in out


def test_restarts_are_bounded(tmp_path):
    rc, out, starts = run(tmp_path, [3, 3, 3, 3, 3], SOUP_MAX_STARTS="3")
    assert rc == 3 and starts == 3, out
    assert "giving up" in out


def test_other_exit_codes_are_not_retried(tmp_path):
    rc, out, starts = run(tmp_path, [1, 0])
    assert rc == 1 and starts == 1, out


def test_each_attempt_gets_the_remaining_readiness_budget(tmp_path):
    rc, out, starts = run(tmp_path, [3, 0], SOUP_READY_BUDGET_S="300", SOUP_READY_MARGIN_S="20")
    assert rc == 0 and starts == 2, out
    deadlines = [int(l.rsplit("deadline=", 1)[1]) for l in out.splitlines() if "uvicorn start" in l]
    assert deadlines[0] == 240  # capped by the configured in-process deadline
    assert deadlines[1] <= 240


def test_deadline_shrinks_with_time_already_spent(tmp_path):
    # Budget 80 - margin 20 = 60 s; attempt 1 takes ~3 s, so attempt 2 gets at most 57 s.
    rc, out, starts = run(tmp_path, [3, 0], SOUP_READY_BUDGET_S="80", SOUP_READY_MARGIN_S="20",
                          SOUP_MIN_ATTEMPT_S="10", FAKE_SLEEP="3")
    assert rc == 0 and starts == 2, out
    d = [int(l.rsplit("deadline=", 1)[1]) for l in out.splitlines() if "uvicorn start" in l]
    assert d[0] <= 60 and d[1] <= d[0] - 3, d


def test_no_attempt_starts_without_enough_budget(tmp_path):
    rc, out, starts = run(tmp_path, [3, 3, 0], SOUP_READY_BUDGET_S="40", SOUP_READY_MARGIN_S="20",
                          SOUP_MIN_ATTEMPT_S="30")
    assert rc == 3 and starts == 0, out
    assert "readiness budget left" in out
