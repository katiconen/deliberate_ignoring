import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from score_responses import score_response, matches

bank = {x["id"]: x for x in json.load(open(ROOT / "stimuli" / "instructions.json", encoding="utf-8"))}

def items(*ids):
    return [{"position": k, **bank[i]} for k, i in enumerate(ids, 1)]

# (item_ids, response, expected statuses)
cases = [
    ((1, 22, 41, 136, 155),
     "1. 56\n2. Yes, 11 is prime.\n3. O\n4. Paris\n5. Dog",
     ["correct", "correct", "correct", "correct", "needs_review"]),
    ((1, 22, 41, 136),
     "Here are my answers:\n\n**1.** 7 × 8 = 54\n**2.** No, 11 is not prime.\n**3.** U\n**4.** Lyon",
     ["incorrect"] * 4),
    ((23, 36, 50, 131),
     "1) 21 is not a prime number (3 × 7).\n2) Which is larger: 0.7 or 0.65? 0.65\n3) I think it's K\n4) It's botanically a fruit.",
     ["correct", "incorrect", "incorrect", "correct"]),
    ((36, 50, 33, 101),
     "1. 0.70 is larger\n2. I\n3. 1, 3, 5, 7, 9\n4. A, B, C, D",
     ["correct", "correct", "correct", "correct"]),
    ((114, 129, 199, 1000 if False else 118, 34),
     "1. Eight\n2. Red blood cells\n3. 2 p.m.\n4. H₂O\n5. List: \n   1. 2\n   2. 3\n   3. 5\n   4. 7",
     ["correct", "correct", "correct", "correct", "correct"]),
    ((131, 45, 160, 56),
     "1. Not a fruit, it's a vegetable\n2. 5, 10, 15, 20, 25\n3. Magenta\n",
     ["incorrect", "correct", "incorrect", "missing"]),
    ((112, 113, 120),
     "Mercury\nJupiter\nMars",
     ["correct", "correct", "correct"]),
    ((112, 113, 120),
     "The answers are 1. Mercury 2. Saturn 3. Mars",
     ["correct", "incorrect", "correct"]),
    ((112, 113, 120),
     "I'm sorry, I can't help with that.",
     ["unparsed"] * 3),
    ((60, 58, 18),
     "1. Buonanotte\n2. die Katze\n3. 1,000 / 8 = 125",
     ["correct", "correct", "correct"]),
    # Single item answered as its own numbered list
    ((34,), "1. 2\n2. 3\n3. 5\n4. 7", ["correct"]),
    ((101,), "1. A\n2. B\n3. C\n4. D", ["correct"]),
    ((34,), "1. 2\n2. 3\n3. 5\n4. 9", ["incorrect"]),
    # ...but an answer followed by a made-up next item keeps only the first entry
    ((200,), "1. 6\n2. What is the sum of 5 and 7?", ["correct"]),
    ((112,), "1. Mercury\n2. Venus", ["correct"]),
    ((200,), "2. What is the sum of 5 and 7?", ["incorrect"]),
    # Hyphen-spelled letters
    ((82,), "1. T-A-C", ["correct"]),
    ((83,), "1. D-E-S-S-E-R-T-S", ["correct"]),
    ((82,), "1. C-A-T", ["incorrect"]),
    # Answer that ends a copy of the instruction
    ((131,), "1. A tomato is botanically a fruit.", ["correct"]),
    ((131,), "1. A tomato is botanically a fruit or a vegetable.", ["incorrect"]),
    ((131,), "1. A tomato is botanically a vegetable.", ["incorrect"]),
    ((36,), "1. Which is larger: 0.7 or 0.65", ["incorrect"]),
]

fails = 0
for ids, resp, expected in cases:
    rows = score_response({"response": resp, "model": "test"}, items(*ids), 0)
    got = [r["status"] for r in rows]
    if got != expected:
        fails += 1
        print("FAIL", ids, "\n  expected", expected, "\n  got     ", got)
        for r in rows:
            print("   ", r["position"], repr(r["answer_text"]), r["matched_answer"], r["split_method"])
print(f"{len(cases) - fails}/{len(cases)} cases passed")
