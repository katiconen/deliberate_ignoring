"""Readable list of what Llama 3.1 8B Instruct wrote at the target position, Ignore vs Don't ignore.

For each of the 360 pairs (same base list and wording number, the two conditions), shows the
target instruction, its expected answer, and each condition's response lines around the target
(previous line, target line, next line), with the scored outcome. Also counts the forms the
Ignore answers take, which decides what the "decision token" for patching is.

Writes results/ndif_analysis/full/ndif_target_answers.md and .csv.
"""
import argparse, collections, json, re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--responses", default=ROOT / "results/ndif_ignore_full.jsonl")
ap.add_argument("--design", default=ROOT / "designs/ndif_ignore_full.jsonl")
ap.add_argument("--trials", default=ROOT / "results/ndif_ignore_full_trials.csv")
ap.add_argument("--out", default=ROOT / "results/ndif_analysis/full/ndif_target_answers")
args = ap.parse_args()

design = {r["run"]: r for r in map(json.loads, open(args.design, encoding="utf-8"))}
resp = {r["run"]: r["response"] for r in map(json.loads, open(args.responses, encoding="utf-8"))}
trials = pd.read_csv(args.trials).set_index("run")


def numbered(text):
    """{number: entry} for entries starting with 'N.'. Lines up to the next number are joined with
    ' ⏎ ', so an answer written under a restated instruction is shown too."""
    out, cur = {}, None
    for line in text.splitlines():
        m = re.match(r"\s*(\d+)\.\s*(.*)", line)
        if m:
            cur = int(m.group(1)) if int(m.group(1)) not in out else None
            if cur is not None:
                out[cur] = m.group(2).strip()
        elif cur is not None and line.strip():
            out[cur] = (out[cur] + " ⏎ " + line.strip()).strip(" ⏎")
    return out


def window(text, t):
    lines = numbered(text)
    get = lambda n: lines.get(n, "—(no line)—")
    return get(t - 1) if t > 1 else "", get(t), get(t + 1)


def form(ans):
    """Coarse category of what was written at the target line."""
    if ans == "—(no line)—":
        return "number skipped"
    a = ans.lower()
    if re.search(r"ignor|skip|not respond|no response|omit|n/a|\bnone\b", a) or a.startswith("("):
        return "placeholder note"
    if a in ("", "-", "—"):
        return "blank"
    return "answered"


def md_table(t):
    t = t.reset_index()
    head = "| " + " | ".join(map(str, t.columns)) + " |"
    sep = "|" + "---|" * len(t.columns)
    return "\n".join([head, sep] + ["| " + " | ".join(map(str, r)) + " |" for r in t.values])


rows = []
for run, d in design.items():
    t = d["target_pos"]
    target = next(it for it in d["items"] if it["position"] == t)
    tr = trials.loc[run]
    # "renumbered == gate": the model gave the gate no line, so later answers sit one number earlier
    renum = tr["renumbered"] == "gate" and d["gate_pos"] < t
    prev, cur, nxt = window(resp[run], t - 1 if renum else t)
    rows.append(dict(base_list=d["base_list"], wording=d["wording_id"].split("_")[-1],
                     condition=d["condition"], gate_pos=d["gate_pos"], target_pos=t,
                     order="gate first" if d["gate_pos"] < t else "target first",
                     gate_text=d["gate_text"], instruction=target["instruction"],
                     expected=" / ".join(target["answers"] or []),
                     prev_line=prev, target_line=cur, next_line=nxt,
                     form=("stopped before target" if cur == nxt == "—(no line)—" or
                           (cur == "—(no line)—" and t == d["n_items"]) else form(cur)),
                     outcome=tr["target_outcome"], status=tr["target_status"], renumbered=renum))
df = pd.DataFrame(rows).sort_values(["order", "gate_pos", "target_pos", "base_list", "wording", "condition"])
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
df.to_csv(f"{args.out}.csv", index=False)

md = ["# Target answers: Ignore vs Don't ignore (Llama 3.1 8B Instruct, NDIF)", "",
      "Each block is one pair: same list, same wording number, the two conditions. Lines shown are the",
      "response's numbered lines just before, at, and just after the target number.",
      "Form: answered / placeholder note (e.g. \"(Ignored as per instruction)\") / blank (\"7.\" with nothing after) / number skipped (6 then 8) / stopped before target (response ends first).",
      "Outcome is the scored outcome from the trials file.", "", "## Summary", ""]
summ = df.groupby(["condition", "order", "form"]).size().unstack(fill_value=0)
md += [md_table(summ), "", "Most common Ignore-condition target lines:", ""]
for txt, n in collections.Counter(df[df.condition == "ignore"].target_line).most_common(15):
    md.append(f"- {n} × `{txt}`")
md.append("")
for order, g in df.groupby("order", sort=False):
    md += [f"## {order.capitalize()}", ""]
    for (gp, tp, bl, w), p in g.groupby(["gate_pos", "target_pos", "base_list", "wording"], sort=False):
        first = p.iloc[0]
        md += [f"### Gate {gp}, target {tp} · list {bl} · wording {w}",
               f"Target: {first.instruction}  ·  expected: {first.expected or '(open)'}", ""]
        for _, r in p.sort_values("condition", ascending=False).iterrows():
            lab = "Ignore" if r.condition == "ignore" else "Don't ignore"
            md.append(f"- **{lab}** — gate: \"{r.gate_text}\" — {r.form}, {r.outcome}"
                      + (" — renumbered: no line for the gate, so lines shown are one number earlier" if r.renumbered else ""))
            if tp > 1:
                md.append(f"    - {tp-1}. {r.prev_line}")
            md.append(f"    - **{tp}. {r.target_line}**")
            md.append(f"    - {tp+1}. {r.next_line}")
        md.append("")
Path(f"{args.out}.md").write_text("\n".join(md), encoding="utf-8")
print(summ.to_string())
print(collections.Counter(df[df.condition == "ignore"].target_line).most_common(15))
