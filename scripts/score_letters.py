"""Score the letter-label test (make_letters.py), with the numbered and bulleted lists of score_bullets_find.py for
comparison. Same content alignment of reply lines to items as score_bullets_pilot.py.

    python scripts/score_letters.py   # -> results/letters_trials.csv, results/letters_quotes.csv
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_bullets_find import ci, quoted  # noqa: E402
from score_bullets_pilot import LETTER_MARK, MARK, align, is_marker, load, score, split_lines  # noqa: E402
from score_gating import NO_SUCH_RE  # noqa: E402
from score_responses import matches  # noqa: E402

ORDER = ["gate first", "target first"]


def labeled(text, lettered):
    """Label position -> line text, by the labels the reply writes."""
    out = {}
    for ln in text.splitlines():
        m = LETTER_MARK.match(ln) if lettered else re.match(r"^[ \t>*_]*\(?(\d{1,2})[.):](?!\d)", ln)
        if m:
            out.setdefault(ord(m.group(1)) - 64 if lettered else int(m.group(1)), ln[m.end():].strip())
    return out


def main():
    trials, quotes = [], []
    for k in ("lettered", "numbered", "lookup"):
        runs = {r["run"]: r for r in load(f"designs/letters_{k}.jsonl")}
        for rec in load(f"results/letters_{k}.jsonl"):
            run, text = runs[rec["run"]], rec["response"]
            tp, gp, let = run["target_pos"], run["gate_pos"], run["list_style"] == "lettered"
            mark = LETTER_MARK if let and LETTER_MARK.search(text) else MARK
            meta = dict(test=run["test"], style=run["list_style"], reply=text)
            if run["test"] in ("lookup", "reference"):
                items = [i for i in run["items"] if i["role"] != "gate"]
                line = text
                if run["test"] == "reference":
                    lines = split_lines(text, mark)
                    j = align(lines, run["items"])[gp - 1]
                    line = "" if j is None else lines[j]
                deny = bool(NO_SUCH_RE.search(line))
                q, t = None if deny else quoted(line, items), run["items"][tp - 1]
                if run["test"] == "reference" and q is None and line and not deny and matches(line, t["instruction"], t["answers"]):
                    q = tp
                quotes.append(dict(**meta, base_list=run["base_list"], gate_pos=gp, target_pos=tp, order=ORDER[int(gp > tp)],
                                   quoted=q, correct=int(q == tp), denies=int(deny), line=line))
            else:
                s = score(rec, run, run["test"], mark)
                at = labeled(text, let).get(tp)
                trials.append({**s, **meta, "labels": len(labeled(text, let)),
                               "marker_at_label": int(at is not None and is_marker(at)),
                               "marked_but_answered": int(at is not None and is_marker(at) and not s["skipped"])})
    t, q = pd.DataFrame(trials), pd.DataFrame(quotes)
    t.to_csv("results/letters_trials.csv", index=False)
    q.to_csv("results/letters_quotes.csv", index=False)
    old = pd.read_csv("results/bullets_find_trials.csv", keep_default_na=False)
    old = old[old.test == "digit"].assign(test="number_gate")
    a = pd.concat([t, old], ignore_index=True)
    a["cell"] = a["style"] + " list, " + a.test.str.replace("_", " ")
    print(q.groupby(["test", "order"])[["correct", "denies"]].agg(["sum", "size"]).to_string())
    print(q.groupby(["test", "target_pos"]).correct.sum().unstack().to_string())
    print("\nTarget not answered\n", a.pivot_table(index=["cell", "order"], columns="condition", values="skipped", aggfunc=["sum", "size"]).to_string())
    print(a[a.condition == "ignore"].pivot_table(index="cell", columns="target_pos", values="skipped", aggfunc="sum").to_string())
    print(a.groupby(["cell", "condition"])[["n_other_skips", "other_wrong", "n_other"]].sum().to_string())
    print(t.groupby(["style", "test", "condition", "order"])[["marker_at_label", "marked_but_answered"]].sum().to_string())
    print("labels per reply\n", t.groupby("style").labels.value_counts().to_string())
    w = a.pivot_table(index=["order", "base_list"], columns=["cell", "condition"], values="skipped")
    e = {c: w[c].ignore - w[c].dont_ignore for c in a.cell.unique()}
    ref, let = "numbered list, number gate", "lettered list, letter gate"
    print("\nIgnore - Do not ignore")
    for o in ORDER + ["all"]:
        def g(v):
            return ci((v if o == "all" else v.loc[o]).to_numpy())
        for c in e:
            print(f"  {o:<12} {c:<30} {g(e[c])}   minus numbered/number: {g(e[c] - e[ref])}")
        print(f"  {o:<12} lettered: letter gate - number gate {g(e[let] - e['lettered list, number gate'])}")


if __name__ == "__main__":
    main()
