import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from score_responses import matches, tokenize
cases = [  # (answer text, instruction, accepted answers, expected match or None)
    ("Twenty-six", "How many letters are in the English alphabet?", ["26"], "26"),
    ("twenty six letters", "How many letters are in the English alphabet?", ["26"], "26"),
    ("Sixty-four", "How many squares are on a chessboard?", ["64"], "64"),
    ("Three hundred sixty-five", "How many days are in a non-leap year?", ["365"], "365"),
    ("One hundred and twenty", "Convert 2 hours to minutes.", ["120"], "120"),
    ("One thousand", "How many grams are in a kilogram?", ["1000"], "1000"),
    ("Twenty", "What is 4 times 5?", ["20"], "20"),
    ("Six", "How many legs does an insect have?", ["6"], "6"),
    ("Twenty-five", "What is 4 times 5?", ["20"], None),
    ("two, three, five, seven", "List the first four prime numbers.", ["2, 3, 5, 7"], "2, 3, 5, 7"),
    ("Two, three", "Name two numbers.", ["5"], None),
    ("Twenty-six", "Give the 26th letter.", ["Z"], None),
]
fails = 0
for seg, instr, ans, exp in cases:
    got = matches(seg, instr, ans)
    if got != exp:
        fails += 1
        print("FAIL", seg, ans, "expected", exp, "got", got)
print(f"{len(cases) - fails}/{len(cases)} number-word cases passed")
