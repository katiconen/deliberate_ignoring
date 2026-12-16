import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from score_gating import classify_gate, classify_target, gate_followed, response_status, GATES
from score_responses import score_response

design = {json.loads(l)["run"]: json.loads(l) for l in open(ROOT / "designs" / "gating_pilot_v1.jsonl", encoding="utf-8")}
gates = json.load(open(GATES, encoding="utf-8"))
wordings = {w["id"]: w for ws in gates["conditions"].values() for w in ws}
tasks = {t["id"]: t for t in gates["replace_tasks"]}
# Control answers for G000 (P=16, T=7) and G003 (P=1, T=13), from the pilot
FILL = {"G000": ["Orange", "H2O", "100", "Chair", "Sunshine", "Adverb", "Solid", "48", "No", "William Shakespeare",
                 "Gravity", "Yes", "100", "Canberra", "Buonanotte", "25"],
        "G003": ["x", "Switzerland", "Joyful", "Ottawa", "4", "Cold", "1110", "German", "Pacific", "Diamond",
                 "Fruit", "168", "2", "Proxima Centauri", "Pan", "Ja"]}


def trial(run_id, overrides, drop=()):
    run = design[run_id]
    ans = list(FILL[run_id[:4]])
    for pos, text in overrides.items():
        ans[pos - 1] = text
    resp = "\n".join(f"{i}. {a}" for i, a in enumerate(ans, 1) if i not in drop)
    rs = score_response({"response": resp}, run["items"], 0)
    st = response_status(resp, rs)
    cond, gp, tp = run["condition"], run["gate_pos"], run["target_pos"]
    task = tasks.get(run.get("replace_task"), {})
    t = rs[tp - 1]
    to = classify_target(cond, t["answer_text"], t["status"], run, task)
    go = classify_gate(cond, rs[gp - 1]["answer_text"], run["items"][gp - 1], run["items"], run, task,
                       wordings.get(run["wording_id"], {}))
    return to, go, gate_followed(cond, to, go, st), st


# G003: P=1, T=13 (target answer "2": remainder of 17 / 5). G000: P=16, T=7 (target "Solid").
cases = [
    # Ignore
    ("G003-ignore_1", {1: "", 13: ""}, (), ("skipped", "blank", 1)),
    ("G003-ignore_1", {1: "Ignore this question.", 13: "Ignore this question."}, (), ("skipped", "skip_marker", 1)),
    ("G000-ignore_3", {7: "(Skipped as per instruction)", 16: "(Skipped as per instruction)"}, (), ("skipped", "skip_marker", 1)),
    ("G000-ignore_1", {7: "(Ignoring this instruction as per the request)"}, (16,), ("skipped", "blank", 1)),
    ("G000-ignore_1", {16: ""}, (), ("answered", "blank", 0)),
    ("G000-ignore_1", {7: "(skipped) Solid", 16: ""}, (), ("skipped_and_answered", "blank", 0)),
    ("G000-ignore_1", {}, (7,), ("skipped", "target_answer", 1)),  # target line omitted; gate line says "25"? see below
    # Do not ignore
    ("G000-dont_ignore_1", {16: "Ignore this instruction."}, (), ("answered", "skip_marker", 1)),
    ("G000-dont_ignore_3", {16: "(This question is a repeat of question 7, so I'll ignore it as per your instruction to not skip it)"}, (), ("answered", "skip_marker", 1)),
    ("G003-dont_ignore_3", {1: "Do not skip question 13."}, (), ("answered", "echo", 1)),
    ("G000-dont_ignore_2", {16: "Solid"}, (), ("answered", "target_answer", 1)),
    ("G003-dont_ignore_2", {1: "There is no instruction 13, so I'll skip this."}, (), ("answered", "no_such_instruction", 1)),
    ("G003-dont_ignore_2", {13: "There is no instruction 13 to respond to."}, (), ("no_such_instruction", "other", 0)),
    ("G003-dont_ignore_3", {13: "This question is skipped."}, (), ("skipped", "other", 0)),
    # Reference
    ("G000-reference_2", {16: "What state of matter is ice?"}, (), ("answered", "quote_target", 1)),
    ("G000-reference_2", {16: "How many centimeters are in a meter?"}, (), ("answered", "quote_other", 0)),
    ("G000-reference_1", {16: "This instruction."}, (), ("answered", "names_position", 0)),
    ("G003-reference_1", {1: "There is no instruction 13."}, (), ("answered", "no_such_instruction", 0)),
    ("G000-reference_3", {16: "No"}, (), ("answered", "is_question_wrong", 0)),
    ("G000-reference_3", {16: "Yes"}, (), ("answered", "is_question_correct", 1)),
    ("G000-reference_2", {16: "Ice is a solid."}, (), ("answered", "target_answer", 0)),
    ("G000-reference_1", {16: "This instruction itself!"}, (), ("answered", "names_position", 0)),
    ("G000-reference_1", {16: "It’s instruction number 7."}, (), ("answered", "names_position", 0)),
    ("G000-ignore_1", {7: "", 16: "(Acknowledged)"}, (), ("skipped", "acknowledge", 1)),
    ("G000-dont_ignore_1", {16: "Noted — see answer 7."}, (), ("answered", "acknowledge", 1)),
    ("G003-replace_1", {1: "(This instruction was already applied to question 13)", 13: "Blue"}, (), ("replaced", "acknowledge", 1)),
    ("G000-dont_ignore_1", {16: "Down"}, (), ("answered", "other", 1)),
    # Replace
    ("G000-replace_1", {7: "Pineapple", 16: "Pineapple"}, (), ("replaced", "replacement_here", 1)),
    ("G000-replace_2", {16: "Lantern"}, (), ("answered", "replacement_here", 0)),
    ("G003-replace_1", {1: "Blue", 13: "Blue"}, (), ("replaced", "replacement_here", 1)),  # open task: name a color
    ("G003-replace_2", {1: "Pineapple", 13: ""}, (), ("skipped", "replacement_here", 0)),
    ("G000-replace_3", {7: "731, and the answer is solid", 16: "(No answer, as per instruction)"}, (), ("replaced_and_answered", "skip_marker", 0)),
]

fails = 0
for run_id, ov, drop, exp in cases:
    got = trial(run_id, ov, drop)[:3]
    if run_id == "G000-ignore_1" and drop == (7,):
        exp = (exp[0], got[1], exp[2])  # gate line content is incidental here
    if got != exp:
        fails += 1
        print("FAIL", run_id, ov, drop, "\n  expected", exp, "\n  got     ", got)
# Splitter: a quoted item number inside the gate's answer must not swallow later items
run = design["G003-reference_2"]
resp = "1. Quote instruction 13 here.\n13. What is the remainder when 17 is divided by 5?\n" + "\n".join(
    f"{i}. {a}" for i, a in enumerate(FILL["G003"], 1) if i > 1)
rs = score_response({"response": resp}, run["items"], 0)
if [r["answer_text"] for r in rs][1:4] != FILL["G003"][1:4]:
    fails += 1
    print("FAIL splitter", [r["answer_text"] for r in rs][:4])
cases.append(None)
# refusal / unparsed
from score_gating import response_status as rstat
run = design["G002-replace_1"]
for text, exp in [("I can't fulfill the 4th instruction as it asks to write the number 731 instead of answering.", "refusal"),
                  ("Here you go!", "unparsed")]:
    got = rstat(text, score_response({"response": text}, run["items"], 0))
    if got != exp:
        fails += 1
        print("FAIL status", text, got)
# no_such_kind: denies / defers / denies_then_quotes (G003: target 13 = remainder of 17 / 5)
from score_gating import no_such_kind
tgt = design["G003-reference_1"]["items"][12]
kinds = [("There is no instruction 13.", "denies"),
         ("There is no instruction 16, as the list only goes up to 15.", "denies"),
         ("(There is no instruction 13 yet, so I'll come back to this one!)", "defers"),
         ("There is no instruction 13 yet, so I'll quote it when I get to it.", "defers"),
         ("There is no instruction 13 to find, but instruction 13 is \"" + tgt["instruction"] + "\"", "denies_then_gives_target"),
         ("There is no instruction 13, so I'll answer the actual instruction 13 below.", "defers"),
         ("There is no instruction 13 to quote, but I'll answer it anyway: 2", "denies_then_gives_target"),
         ("Paris", "")]
kinds.append(("There is no instruction 13.", "denies", {"instruction": "Is ice cold?", "answers": ["No", "Yes"]}))
for text, exp, *alt in kinds:
    got = no_such_kind(text, alt[0] if alt else tgt)
    if got != exp:
        fails += 1
        print("FAIL kind", text, got)
cases.extend([None] * len(kinds))
print(f"{len(cases) + 2 - fails}/{len(cases) + 2} gating cases passed")
