"""Finding line ends and their tokens for activation caching (ndif_activations.py). No network."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from ndif_activations import ANSWER_RE, answer_first_char, line_ends, token_at

ok, total = 0, 0


def check(name, got, want):
    global ok, total
    total += 1
    if got == want:
        ok += 1
    else:
        print("FAIL", name, got, want)


text = "1. Blue\n\n2. 9  \n3. Paris"
check("line ends", line_ends(text), [("1. Blue", 6, 7), ("2. 9  ", 12, 15), ("3. Paris", 23, None)])
check("slice", line_ends("ab\n1. x\n2. y\ncd", 3, 12), [("1. x", 6, 7), ("2. y", 11, 12)])
# Tokens "1." " Blue" "\n\n" ... : the end of "Blue" is token 1, its line break token 2.
offsets = [(0, 2), (2, 7), (7, 9), (9, 11)]
check("token of last char", token_at(offsets, 6), 1)
check("token of break", token_at(offsets, 7), 2)
for line, want in [("7. Hola", 7), ("**7.** Hola", 7), ("7) Hola", 7), ("Here are the answers:", None)]:
    m = ANSWER_RE.match(line)
    check(f"answer number {line!r}", int(m.group(1)) if m else None, want)
# First character of the answer after its number; the line starts at index 10 of the full text.
for line, want in [("7. Hola", 13), ("**7.** Hola", 17), ("7.Hola", 12), ("7.", None), ("7. **Hola**", 15)]:
    check(f"answer start {line!r}", answer_first_char(line, 10 + len(line.rstrip()) - 1), want)
print(f"{ok}/{total} activation-position cases passed")
