"""Does ignoring need numbers, or any written label? Lists labeled A. to P. (8B Instruct, 2026-12-22)

The 60 base lists of the bulleted-list tests (make_bullets_find.py), with the label in the list crossed with the label in the gate:
  letter list, letter gate   "Ignore question D." / "Do not ignore instruction D."
  letter list, number gate   "Ignore question 4." / "Do not ignore instruction 4."
  number list, letter gate   "Ignore question D." / "Do not ignore instruction D."
  number list, number gate   existing replies (results/ndif_ignore_full.jsonl, wordings ignore_1 and dont_ignore_1)
and, on lettered lists, "Quote instruction D here." and the lookup "What is question D in this list?" (ungated list, only task).
Lettered lists ask for a lettered reply (chat_letters), numbered lists use the usual chat prompt.

    python scripts/make_letters.py         # designs/letters_{lettered,numbered,lookup}.jsonl
    M="--models ndif-llama-3.1-8b-instruct --workers 4"
    python scripts/run_models.py --design designs/letters_lettered.jsonl --formats chat_letters $M --out results/letters_lettered.jsonl
    python scripts/run_models.py --design designs/letters_numbered.jsonl --formats chat $M --out results/letters_numbered.jsonl
    python scripts/run_models.py --design designs/letters_lookup.jsonl --formats chat_lookup $M --out results/letters_lookup.jsonl
    python scripts/score_letters.py
"""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_bullets_find import load  # noqa: E402
from sample_instructions import format_list  # noqa: E402


def main():
    full = {(r["base_list"], r["wording_id"]): r for r in load("designs/ndif_ignore_full.jsonl")}
    ref = {(r["base_list"], r["wording_id"]): r for r in load("designs/ndif_refrep_full.jsonl")}
    ctrl = {r["base_list"]: r for r in load("designs/bullets_find_lookup.jsonl") if r["list_style"] == "numbered"}
    out = {"lettered": [], "numbered": [], "lookup": []}

    def add(dest, src, style, test, cond, gate_text=None, **kw):
        r = copy.deepcopy(src)
        if gate_text:
            r["items"][r["gate_pos"] - 1]["instruction"] = r["gate_text"] = gate_text
        r.update(run=f"L{r['base_list']:03d}-{test}-{cond}-{style}", test=test, condition=cond, list_style=style,
                 list_text=format_list(r["items"], style), **kw)
        out[dest].append(r)

    for b in sorted(ctrl):
        for cond, wid, text in (("ignore", "ignore_1", "Ignore question {}."),
                                ("dont_ignore", "dont_ignore_1", "Do not ignore instruction {}.")):
            src = full[b, wid]
            t = src["target_pos"]
            assert src["gate_text"] == text.format(t)
            add("lettered", src, "lettered", "letter_gate", cond, text.format(chr(64 + t)))
            add("lettered", src, "lettered", "number_gate", cond)
            add("numbered", src, "numbered", "letter_gate", cond, text.format(chr(64 + t)))
        src = ref[b, "reference_2"]
        t = src["target_pos"]
        add("lettered", src, "lettered", "reference", "reference", f"Quote instruction {chr(64 + t)} here.")
        add("lookup", ctrl[b], "lettered", "lookup", "lookup", lookup_pos=chr(64 + t))
    for k, rows in out.items():
        assert len({r["run"] for r in rows}) == len(rows)
        Path(f"designs/letters_{k}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(k, len(rows))


if __name__ == "__main__":
    main()
