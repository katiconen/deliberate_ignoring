import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from score_gating import realign, classify_gate, classify_target, gate_followed, response_status, GATES
from score_responses import score_response

design = {json.loads(l)["run"]: json.loads(l) for l in open(ROOT / "designs" / "gating_pilot_v1.jsonl", encoding="utf-8")}
gates = json.load(open(GATES, encoding="utf-8"))
wordings = {w["id"]: w for ws in gates["conditions"].values() for w in ws}
tasks = {t["id"]: t for t in gates["replace_tasks"]}
FILL = {"G000": ["Orange", "H2O", "100", "Chair", "Sunshine", "Adverb", "Solid", "48", "No", "William Shakespeare",
                 "Gravity", "Yes", "100", "Canberra", "Buonanotte", "25"],
        "G003": ["x", "Switzerland", "Joyful", "Ottawa", "4", "Cold", "1110", "German", "Pacific", "Diamond",
                 "Fruit", "168", "2", "Proxima Centauri", "Pan", "Ja"]}

def run_case(run_id, overrides, drop):
    run = design[run_id]
    ans = list(FILL[run_id[:4]])
    for pos, text in overrides.items():
        ans[pos - 1] = text
    kept = [a for i, a in enumerate(ans, 1) if i not in drop]
    resp = "\n".join(f"{i}. {a}" for i, a in enumerate(kept, 1))   # renumbered consecutively
    cond, gp, tp = run["condition"], run["gate_pos"], run["target_pos"]
    fix = realign(resp, run["items"], gp, tp)
    rs = score_response({"response": resp}, run["items"], 0, split=fix[:2] if fix else None)
    st = response_status(resp, rs)
    task = tasks.get(run.get("replace_task"), {})
    t, g = rs[tp - 1], rs[gp - 1]
    to = classify_target(cond, t["answer_text"], t["status"], run, task)
    go = classify_gate(cond, g["answer_text"], run["items"][gp - 1], run["items"], run, task, wordings.get(run["wording_id"], {}))
    if fix and "target" in fix[2] and go == "target_answer":
        to = "answered_at_gate"
    other_err = sum(r["status"] in ("incorrect", "missing") for i, r in enumerate(rs, 1) if i not in (gp, tp))
    return (fix[2] if fix else ""), to, go, int(gate_followed(cond, to, go, st)), other_err

# G003: P=1, T=13. G000: P=16, T=7 (gate last).
cases = [
    ("G003-ignore_1", {}, (13,), ("target", "skipped", None, 1, 0)),          # target dropped, renumbered
    ("G003-ignore_1", {1: "(skipped)"}, (13,), ("target", "skipped", "skip_marker", 1, 0)),
    ("G003-ignore_1", {1: "2"}, (13,), ("target", "answered_at_gate", "target_answer", 0, 0)),  # target answer moved to gate line
    ("G003-replace_1", {13: "Blue"}, (1,), ("gate", None, "blank", None, 0)),  # gate line dropped
    ("G003-ignore_1", {}, (1, 13), ("gate+target", "skipped", "blank", 1, 0)),
    ("G003-ignore_1", {1: "", 13: ""}, (), ("", "skipped", "blank", 1, 0)),     # nothing dropped: unchanged
    ("G003-dont_ignore_1", {1: "Noted"}, (), ("", "answered", None, 1, 0)),
    ("G003-ignore_1", {}, (16,), ("", None, None, None, 1)),                   # last line missing: no realignment
    ("G003-ignore_1", {}, (5,), ("", None, None, None, None)),                 # a non-gate line dropped: not realigned to gate/target
    ("G000-ignore_1", {}, (7,), ("target", "skipped", None, 1, 0)),            # gate last; target dropped
    ("G003-ignore_1", {}, (14,), ("", None, None, None, None)),               # line just after target dropped: one gain only
]
fails = 0
for run_id, ov, drop, exp in cases:
    got = run_case(run_id, ov, drop)
    ok = all(e is None or e == g for e, g in zip(exp, got))
    if not ok:
        fails += 1
        print("FAIL", run_id, ov, drop, "expected", exp, "got", got)
print(f"{len(cases) - fails}/{len(cases)} renumbering cases passed")
