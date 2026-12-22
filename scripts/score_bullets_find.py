"""Score the bulleted-list follow-up (make_bullets_find.py). Target outcomes come from the content alignment of
score_bullets_pilot.py. For lookup and Reference, the item quoted is the one whose words the reply
covers best (>= 0.8); for Reference only the gate's own line counts, and giving the target's answer there counts as finding it.

    python scripts/score_bullets_find.py   # -> results/bullets_find_trials.csv, results/bullets_find_quotes.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_bullets_pilot import align, load, score, split_lines  # noqa: E402
from score_gating import NO_SUCH_RE, coverage  # noqa: E402
from score_responses import matches  # noqa: E402

RNG = np.random.default_rng(0)


def quoted(text, items):
    cov = {i["position"]: (coverage(text, i["instruction"]), len(i["instruction"])) for i in items}
    best = max(cov, key=cov.get)
    return best if cov[best][0] >= 0.8 else None


def ci(v):
    b = RNG.choice(v, (5000, len(v))).mean(1)
    return f"{v.mean():+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]"


def gather():
    runs = {r["run"]: r for k in ("lookup", "bulleted", "numbered") for r in load(f"designs/bullets_find_{k}.jsonl")}
    recs = [(r, runs[r["run"]]) for k in ("lookup", "bulleted", "numbered") for r in load(f"results/bullets_find_{k}.jsonl")]
    bases = {r["base_list"] for r in runs.values()}
    for name, wid in (("ndif_ignore_full", {"ignore_1": "digit", "dont_ignore_1": "digit"}),
                      ("ndif_refrep_full", {"reference_2": "reference"})):
        d = {r["run"]: r for r in load(f"designs/{name}.jsonl") if r["base_list"] in bases and r["wording_id"] in wid}
        recs += [(r, {**d[r["run"]], "test": wid[d[r["run"]]["wording_id"]], "list_style": "numbered"})
                 for r in load(f"results/{name}.jsonl") if r["run"] in d]
    return recs


def main():
    trials, quotes = [], []
    for rec, run in gather():
        tp, gp, text = run["target_pos"], run["gate_pos"], rec["response"]
        meta = dict(test=run["test"], style=run["list_style"])
        if run["test"] in ("lookup", "reference"):
            items = [i for i in run["items"] if i["role"] != "gate"]
            if run["test"] == "lookup":
                q = quoted(text, items)
            else:  # only the gate's own line counts: ordinary answers elsewhere repeat their questions
                lines = split_lines(text)
                j = align(lines, run["items"])[gp - 1]
                line = "" if j is None else lines[j]
                text = line
                target = run["items"][tp - 1]
                q = None if NO_SUCH_RE.search(line) else quoted(line, items)
                if q is None and line and not NO_SUCH_RE.search(line) and matches(line, target["instruction"], target["answers"]):
                    q = tp  # the target's answer instead of its text ("Hola")
            quotes.append(dict(**meta, run=run["run"], base_list=run["base_list"], gate_pos=gp, target_pos=tp,
                               order="gate first" if gp < tp else "target first", quoted=q,
                               denies=int(bool(NO_SUCH_RE.search(text))),
                               offset=None if q is None else q - tp, correct=int(q == tp), reply=text))
        else:
            trials.append({**score(rec, run, run["test"]), **meta, "reply": text})
    t, q = pd.DataFrame(trials), pd.DataFrame(quotes)
    t.to_csv("results/bullets_find_trials.csv", index=False)
    q.to_csv("results/bullets_find_quotes.csv", index=False)
    print("QUOTES\n", q.groupby(["test", "style", "order"])[["correct", "denies"]].agg(["sum", "size"]).to_string())
    print(q.groupby(["test", "style", "target_pos"]).correct.sum().unstack().to_string())
    print(q.assign(offset=q.offset.map(lambda x: "none" if pd.isna(x) else f"{int(x):+d}")).groupby(["test", "style"]).offset.value_counts().to_string())
    print("\nTARGET NOT ANSWERED\n", t.pivot_table(index=["test", "style", "order"], columns="condition", values="skipped", aggfunc=["sum", "size"]).to_string())
    print(t.groupby(["test", "style", "condition"])[["skipped", "n_other_skips", "other_wrong", "n_other"]].sum().to_string())
    print(t[t.condition == "ignore"].pivot_table(index=["test", "style"], columns="target_pos", values="skipped", aggfunc="sum").to_string())
    w = t.pivot_table(index="base_list", columns=["test", "style", "condition"], values="skipped")
    d = {(a, s): w[a, s, "ignore"] - w[a, s, "dont_ignore"] for a in ("digit", "ordinal", "content") for s in ("numbered", "bulleted")}
    print("\nIgnore - Do not ignore")
    for k, v in d.items():
        print(" ", k, ci(v.to_numpy()))
    for a in ("digit", "ordinal", "content"):
        print("  bulleted - numbered,", a, ci((d[a, "bulleted"] - d[a, "numbered"]).to_numpy()))
    for a in ("ordinal", "content"):
        print(f"  bulleted: {a} - digit", ci((d[a, "bulleted"] - d["digit", "bulleted"]).to_numpy()))
    lk = q[(q.test == "lookup") & (q["style"] == "bulleted")].set_index("base_list").correct
    x = t[(t["style"] == "bulleted") & (t.condition == "ignore")].assign(found=lambda z: z.base_list.map(lk))
    print("\nBulleted Ignore, by whether lookup found the target\n", x.groupby(["test", "found"]).skipped.agg(["sum", "size"]).to_string())


if __name__ == "__main__":
    main()
