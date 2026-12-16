"""Splitting of responses written from the last item to the first (prompt format chat_reverse)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from score_responses import split_reverse, split_response

CASES = [
    ("reversed", "3. Paris\n2. 9\n1. Blue", 3, {1: "Blue", 2: "9", 3: "Paris"}, "reversed"),
    ("intro line", "Here are the answers:\n\n3. Paris\n2. 9\n1. Blue", 3, {1: "Blue", 2: "9", 3: "Paris"}, "reversed"),
    ("normal order anyway", "1. Blue\n2. 9\n3. Paris", 3, {1: "Blue", 2: "9", 3: "Paris"}, "numbered"),
    ("one item missing", "4. Au\n3. Paris\n1. Blue", 4, {1: "Blue", 3: "Paris", 4: "Au"}, "reversed"),
    ("bold numbers", "**3.** Paris\n**2.** 9\n**1.** Blue", 3, None, "reversed"),
]
ok = 0
for name, text, n, want, method in CASES:
    segs, got = split_reverse(text, n)
    good = got == method and (want is None or segs == want)
    ok += good
    if not good:
        print("FAIL", name, got, segs)
# The normal splitter is unchanged.
good = split_response("1. Blue\n2. 9\n3. Paris", 3) == ({1: "Blue", 2: "9", 3: "Paris"}, "numbered")
ok += good
if not good:
    print("FAIL normal splitter")
print(f"{ok}/{len(CASES) + 1} reverse-order cases passed")
