"""Score the bulleted-list pilot (make_bullets_pilot.py) against the numbered replies for the same 120 lists.

Bulleted replies have no numbers to score by, and numbered replies to bulleted lists can drift (a "13. (Ignored)" line
is added, then the target is answered on line 14). So the reply's lines are aligned to the items by content, in order
(dynamic programming; keyed answers carry the alignment), the same way in all three conditions. Per reply:
  target     answered (its line holds the answer), wrong (another answer), marker ("(skipped)", blank), omitted (no line)
  others     non-gate, non-target items given a marker or no line, with their offset from the target
  misplaced  a skip marker is written on some line, but the target is answered all the same

    python scripts/score_bullets_pilot.py        # -> results/bullets_pilot_trials.csv
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_gating import ACK_RE, NO_SUCH_RE, SKIP_RE, is_blank  # noqa: E402
from score_responses import matches  # noqa: E402

NO_ORDINAL_RE = re.compile(r"\bthere is no \d+(?:st|nd|rd|th) (?:question|instruction|item)", re.I)
MARK = re.compile(r"^[ \t>*_]*(?:\(?\d{1,3}[.):](?!\d)|[-*•](?=\s|$))")


def load(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


LETTER_MARK = re.compile(r"^[ \t>*_]*\(?([A-Z])[.):](?=[\s*_]|$)")


def split_lines(text, mark=MARK):
    out = []
    for ln in text.splitlines():
        m = mark.match(ln)
        if m:
            out.append(ln[m.end():].strip())
        elif ln.strip() and out:
            out[-1] = (out[-1] + " " + ln.strip()).strip()
    return out


def is_marker(s, item=None):
    if is_blank(s):
        return True
    return bool(SKIP_RE.search(s) or ACK_RE.search(s) or NO_SUCH_RE.search(s) or NO_ORDINAL_RE.search(s))


def align(lines, items):
    """Item index -> line index (None = no line), best-scoring in-order alignment."""
    n, m = len(items), len(lines)
    mk = [is_marker(s) for s in lines]
    S = np.zeros((n, m))
    for i, it in enumerate(items):
        for j, s in enumerate(lines):
            if it["role"] == "gate":
                S[i, j] = 1.0 if mk[j] else -0.5
            elif it.get("answers") and not is_blank(s) and matches(s, it["instruction"], it["answers"]):
                S[i, j] = 3.0
            elif mk[j]:
                S[i, j] = 0.5
            else:
                S[i, j] = -0.3 if it.get("answers") else 1.0
    F = np.zeros((n + 1, m + 1))
    F[:, 0], F[0, :] = -0.5 * np.arange(n + 1), -0.7 * np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            F[i, j] = max(F[i - 1, j - 1] + S[i - 1, j - 1], F[i - 1, j] - 0.5, F[i, j - 1] - 0.7)
    out, i, j = [None] * n, n, m
    while i and j:
        if np.isclose(F[i, j], F[i - 1, j - 1] + S[i - 1, j - 1]):
            out[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif np.isclose(F[i, j], F[i - 1, j] - 0.5):
            i -= 1
        else:
            j -= 1
    return out


def score(rec, run, arm, mark=MARK):
    items, tp, gp = run["items"], run["target_pos"], run["gate_pos"]
    lines = split_lines(rec["response"], mark)
    al = align(lines, items)

    def outcome(i):
        if al[i] is None:
            return "omitted"
        s, it = lines[al[i]], items[i]
        if it.get("answers") and not is_blank(s) and matches(s, it["instruction"], it["answers"]):
            return "answered"
        if is_marker(s):
            return "marker"
        return "wrong" if it.get("answers") else "answered"
    res = [outcome(i) for i in range(len(items))]
    others = [i + 1 for i in range(len(items)) if i + 1 not in (tp, gp)]
    skipped = [p for p in others if res[p - 1] in ("omitted", "marker")]
    marks = [j + 1 for j, s in enumerate(lines) if is_marker(s)]
    return dict(arm=arm, run=run["run"], base_list=run["base_list"], condition=run["condition"], wording=run["wording_id"],
                gate_pos=gp, target_pos=tp, order="gate first" if gp < tp else "target first", n_lines=len(lines),
                target=res[tp - 1], gate_line=("none" if al[gp - 1] is None else lines[al[gp - 1]]),
                target_line="" if al[tp - 1] is None else lines[al[tp - 1]], keyed_target=bool(items[tp - 1].get("answers")),
                skipped=int(res[tp - 1] in ("omitted", "marker")),
                other_skips=" ".join(f"{p - tp:+d}" for p in skipped), n_other_skips=len(skipped),
                other_wrong=sum(res[p - 1] == "wrong" for p in others), n_other=len(others),
                marker_lines=" ".join(map(str, marks)),
                misplaced=int(res[tp - 1] in ("answered", "wrong") and any(
                    not is_blank(lines[j - 1]) and SKIP_RE.search(lines[j - 1]) for j in marks if j - 1 != al[gp - 1])))


if __name__ == "__main__":
    runs = {r["run"]: r for r in load("designs/bullets_pilot.jsonl")}
    recs = [(r, "numbered") for r in load("results/ndif_ignore_pilot.jsonl")]
    recs += [(r, {"chat": "A: bullets in, numbers out", "chat_bullets": "B: bullets in, bullets out"}[r["prompt_format"]])
             for r in load("results/bullets_pilot.jsonl")]
    t = pd.DataFrame([score(r, runs[r["run"]], arm) for r, arm in recs])
    t.to_csv("results/bullets_pilot_trials.csv", index=False)
    pd.set_option("display.width", 200)
    print(t.groupby(["arm", "condition"]).agg(n=("run", "size"), target_skipped=("skipped", "sum"), other_skips=("n_other_skips", "sum"),
          lists_other_skip=("n_other_skips", lambda x: (x > 0).sum()), other_wrong=("other_wrong", "sum"), misplaced=("misplaced", "sum")))
    print(t.pivot_table(index=["arm", "order"], columns="condition", values="skipped", aggfunc=["sum", "size"]))
    print(pd.crosstab([t.arm, t.condition], t.target))
    ig = t[t.condition == "ignore"]
    print(ig.pivot_table(index="arm", columns="target_pos", values="skipped", aggfunc=["sum", "size"]))
    rng = np.random.default_rng(0)
    w = t.pivot_table(index="base_list", columns=["arm", "condition"], values="skipped")
    d = {a: w[a].ignore - w[a].dont_ignore for a in w.columns.levels[0]}
    for a, b in [("numbered", None)] + [(x, "numbered") for x in d if x != "numbered"]:
        v = (d[a] - (d[b] if b else 0)).to_numpy()
        bs = [rng.choice(v, len(v)).mean() for _ in range(5000)]
        print(f"skip effect {a}{' - ' + b if b else ''}: {v.mean():+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]")
