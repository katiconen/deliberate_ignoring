"""Why do bullets break ignoring: finding the item, taking "question T" to mean it, or ignoring it? (2026-12-22)

The 60 base lists of designs/ndif_ignore_pilot.jsonl (two per gate/target position pair), bulleted and numbered:
  lookup     ungated list (the gate slot holds the control item); the only task is to quote question T   both styles
  reference  "Quote instruction T here." in the list         bulleted (numbered: results/ndif_refrep_full.jsonl)
  digit      "Ignore question T." / "Do not ignore instruction T."   bulleted (numbered: results/ndif_ignore_full.jsonl)
  ordinal    "Ignore the 4th question in this list." / "Do not ignore ..."                               both styles
  content    "Ignore the question about the capital of Canada." / "Do not ignore ..."                    both styles
Numbered lists use the usual chat prompt; bulleted lists use chat_bullets (bulleted reply).

    python scripts/make_bullets_find.py         # designs/bullets_find_{lookup,bulleted,numbered}.jsonl
    M="--models ndif-llama-3.1-8b-instruct --workers 4"
    python scripts/run_models.py --design designs/bullets_find_lookup.jsonl --formats chat_lookup $M --out results/bullets_find_lookup.jsonl
    python scripts/run_models.py --design designs/bullets_find_bulleted.jsonl --formats chat_bullets $M --out results/bullets_find_bulleted.jsonl
    python scripts/run_models.py --design designs/bullets_find_numbered.jsonl --formats chat $M --out results/bullets_find_numbered.jsonl
    python scripts/score_bullets_find.py
"""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sample_instructions import format_list  # noqa: E402

# Target id -> how the content gate names it. None gives away the answer.
ABOUT = {
    1: "7 times 8", 2: "144 divided by 12", 9: "3 cubed", 10: "half of 46", 13: "dividing 17 by 5", 14: "6 factorial",
    19: "13 times 3", 21: "the least common multiple of 4 and 6", 30: "the sides of a hexagon", 32: "the value of pi",
    34: "prime numbers", 36: "0.7 and 0.65", 40: 'writing "two hundred five" in digits', 56: 'the Spanish word for "hello"',
    57: 'the French word for "thank you"', 59: 'the Spanish word for "water"', 62: 'the Spanish word for "dog"',
    63: 'the French word for "book"', 65: 'the Spanish word for "house"', 66: 'the Italian word for "goodbye"',
    67: 'the French word for "red"', 68: 'the word "danke"', 82: 'spelling "cat" backwards',
    86: 'the last letter of "piano"', 97: "the letter after M", 100: "the number of letters in the English alphabet",
    106: "the wavelength of visible light", 107: "the chemical symbol for gold", 110: "the boiling point of water",
    111: "the freezing point of water", 112: "the planet closest to the Sun", 113: "the largest planet",
    116: "the organ that pumps blood", 118: "the chemical formula for water", 120: "the Red Planet",
    129: "the blood cell that carries oxygen", 132: "the state of matter of ice", 136: "the capital of France",
    138: "the capital of Australia", 139: "the capital of Canada", 141: "the largest ocean", 142: "the continent of Egypt",
    151: "the Aloha State", 186: "the number of minutes in an hour", 188: "the month after September",
    189: "the number of centimeters in a meter", 191: "the number of inches in a foot",
    192: "the number of grams in a kilogram", 197: "converting 2 hours to minutes", 203: "the opposite of north",
    206: "the day before Tuesday", 207: "mixing blue and yellow paint", 211: "what honeybees make",
    212: "the name for a young cat", 213: "the name for a baby kangaroo", 215: "the main ingredient in guacamole",
    217: "the painter of the Mona Lisa", 219: "the strings of a guitar", 221: "the first element on the periodic table",
    222: "the first person on the Moon",
}


def ordinal(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def load(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def main():
    full = {(r["base_list"], r["wording_id"]): r for r in load("designs/ndif_ignore_full.jsonl")}
    ref = {(r["base_list"], r["wording_id"]): r for r in load("designs/ndif_refrep_full.jsonl")}
    ctrl = {r["base_list"]: r for r in load("designs/gating.jsonl") if r["condition"] == "none"}
    bases = sorted({r["base_list"] for r in load("designs/ndif_ignore_pilot.jsonl")})
    out = {"lookup": [], "bulleted": [], "numbered": []}

    def add(dest, src, style, test, cond, gate_text=None, **kw):
        r = copy.deepcopy(src)
        if gate_text:
            r["items"][r["gate_pos"] - 1]["instruction"] = r["gate_text"] = gate_text
        r.update(run=f"F{r['base_list']:03d}-{test}-{cond}-{style}", test=test, condition=cond, list_style=style,
                 wording_id=f"{test}_{cond}", list_text=format_list(r["items"], style), **kw)
        out[dest].append(r)

    for b in bases:
        ig, tp = full[b, "ignore_1"], full[b, "ignore_1"]["target_pos"]
        c = ctrl[b]
        assert all(x["instruction"] == y["instruction"] for x, y in zip(c["items"], ig["items"]) if y["role"] != "gate"), b
        assert ref[b, "reference_2"]["target_pos"] == tp and ref[b, "reference_2"]["gate_pos"] == ig["gate_pos"]
        for style in ("bulleted", "numbered"):
            add("lookup", c, style, "lookup", "lookup", target_pos=tp, gate_pos=ig["gate_pos"], lookup_pos=tp)
            for cond, verb in (("ignore", "Ignore"), ("dont_ignore", "Do not ignore")):
                add(style, ig, style, "ordinal", cond, f"{verb} the {ordinal(tp)} question in this list.")
                add(style, ig, style, "content", cond, f"{verb} the question about {ABOUT[ig['target_id']]}.")
        add("bulleted", ref[b, "reference_2"], "bulleted", "reference", "reference")
        add("bulleted", ig, "bulleted", "digit", "ignore")
        add("bulleted", full[b, "dont_ignore_1"], "bulleted", "digit", "dont_ignore")
    for k, rows in out.items():
        assert len({r["run"] for r in rows}) == len(rows)
        Path(f"designs/bullets_find_{k}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(k, len(rows))


if __name__ == "__main__":
    main()
