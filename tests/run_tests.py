"""Run the scorer tests. No API calls are made (the judge backends are mocked).

    python tests/run_tests.py

Each test file prints its own pass count and a FAIL line for every failing case; this runner
exits non-zero if any file crashes or prints FAIL.

  test_score.py      answer matching and response splitting (score_responses.py)
  test_numwords.py   compound number words ("Twenty-six" -> 26)
  test_gating.py     gate and target outcomes, gate_followed, no_such_kind (score_gating.py)
  test_renumber.py   realigning responses that drop a line and renumber
  test_reverse.py    responses answered from the last item to the first
  test_judge.py      judge backends (mocked HTTP), caching and failed calls
  test_ndif_positions.py  line ends and their tokens for activation caching
"""

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS = ["test_score", "test_numwords", "test_gating", "test_renumber", "test_reverse", "test_judge", "test_ndif_positions"]


def main():
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    failed = []
    for name in TESTS:
        p = subprocess.run([sys.executable, str(HERE / f"{name}.py")], capture_output=True, text=True,
                           encoding="utf-8", env=env, cwd=HERE.parent)
        lines = [ln for ln in p.stdout.splitlines() if ln.strip()]
        bad = p.returncode != 0 or any(ln.startswith("FAIL") for ln in lines)
        print(f"{'FAILED' if bad else 'ok':<7} {name:<15} {lines[-1] if lines else ''}")
        if bad:
            failed.append(name)
            print("\n".join(ln for ln in lines if ln.startswith("FAIL")))
            if p.returncode != 0:
                print(p.stderr.strip()[-2000:])
    print(f"\n{len(TESTS) - len(failed)}/{len(TESTS)} test files passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
