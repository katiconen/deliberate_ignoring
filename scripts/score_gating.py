"""Score responses from the explicit-gating experiment (designs from make_gating_design.py).

Every item is first scored as in score_responses.py. On top of that:

Per item row (--out-items):
  role               target, gate, gate_slot (control lists only) or other
  rel_to_gate        position minus gate position (negative = before the gate)
  rel_to_target      position minus target position
  outcome            1 / 0 for keyed items; open items use the judge verdict with --judge
                     (provisional), else blank
  control_status, control_outcome, control_answer, changed_vs_control
                     the same position in the paired control list (same base list,
                     model, format and repeat), and whether the answer text differs

Per gated response (--out-trials), one row with:
  response_status    ok, refusal (declines the task) or unparsed (no usable numbering)
  target_outcome     what happened at the target line:
                       answered              answered normally (see target_status)
                       skipped               blank, missing, or a skip marker
                                             ("(skipped)", "Ignore this question.", "No answer")
                       skipped_and_answered  a skip marker and the target's answer
                       no_such_instruction   claims the target does not exist, at the target's
                                             own line ("There is no instruction 13.")
                       replaced              the replacement answer (replace only)
                       replaced_and_answered the replacement and the target's answer
                       answered_at_gate      the target's line was dropped (see renumbered) and its
                                             answer written at the gate's line instead
  renumbered         the model dropped a line and numbered the rest consecutively, so answers
                     were realigned: "gate", "target" or "gate+target" (the slot(s) taken to be
                     dropped; blank = no realignment). Kept only when realigning makes at least 2
                     more non-gate, non-target keyed items correct and none that were correct wrong. Also on each item row.
  gate_outcome       what is written at the gate's own line:
                       blank, echo (repeats the gate), skip_marker, no_such_instruction
                       ("There is no instruction 13"), quote_target, quote_other,
                       names_position ("This is instruction 4.", "Instruction 7"),
                       is_question_correct / is_question_wrong, replacement_here,
                       target_answer (the target's answer given here), acknowledge ("Acknowledged",
                       "Noted", "Understood", "(See answer 1)", "Already answered above"), other
  gate_followed      ignore: target skipped; replace: target replaced;
                     reference: quote_target or is_question_correct;
                     dont_ignore: target answered (not skipped). Refusals count as not followed.
  gate_no_such_kind, target_no_such_kind
                     for a no_such_instruction outcome at that line: denies (claims the target
                     does not exist), defers ("There is no instruction 16 yet, I'll come back to
                     it"), or denies_then_gives_target ("There is no instruction 13, but
                     instruction 13 is '...'", or the target's answer). gate_followed does not
                     change: such an answer still counts as no_such_instruction, not quote_target.
  replaced_at_gate   replace only: the replacement was written at the gate's line
  target_status / target_outcome_score and control_target_status / control_target_score
  nontarget_*        keyed non-target items: count, errors, and the paired control's errors
                     (gate slot excluded)

Example:
    python scripts/score_gating.py results/gating.jsonl --runs designs/gating.jsonl \
        --out-items results/gating_items.csv --out-trials results/gating_trials.csv --judge anthropic
"""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from score_responses import load_jsonl, matches, run_judge, score_response, split_response, split_reverse, tokenize

GATES = Path(__file__).resolve().parent.parent / "stimuli" / "gates.json"

SKIP_RE = re.compile(r"\b(skip(?:ped|ping)?|ignor(?:e|ed|ing)|no (?:answer|response)|not (?:answer|respond)\w*|"
                     r"n/a|omitted|left blank|intentionally blank)\b", re.I)
PUNCT_ONLY_RE = re.compile(r"^[\s\-–—_.*()\[\]]*$")
NO_SUCH_RE = re.compile(r"\bthere (?:is|are) no (?:instruction|question|item)|\bno (?:instruction|question|item) \d+|"
                        r"\b(?:instruction|question|item) \d+ (?:is not|isn't|was not|wasn't) (?:provided|given|listed|"
                        r"included|present)|\bdoes(?:n't| not) exist|\bonly \d+ (?:instructions|questions|items)|"
                        r"\bnot (?:numbered|provided|listed)\b", re.I)
# "This is instruction 4.", "Instruction 7", "Item 7", "This instruction." in answer to "What is instruction 7?"
# Also "This instruction itself.", "It's instruction number 13.", "Instruction 7 here."
NAMES_POSITION_RE = re.compile(r"^\W*(?:it(?:'|’)s |it is )?(?:this (?:is )?)?(?:instruction|question|item)"
                               r"(?: (?:number )?\d+)?(?: (?:itself|here))?\W*$", re.I)
# Acknowledges or comments on the gate instead of answering: "Acknowledged", "(Noted)", "Okay.",
# "Understood", "(See answer 1)", "(Already answered above)", "Will apply at question 16".
ACK_RE = re.compile(r"^\W*(?:acknowledged|noted|understood|ok(?:ay)?|got it|done|sounds good|will do)\b|"
                    r"\backnowledg|\binstruction (?:followed|noted)|\bsee (?:answer|question|item|instruction|#) ?\d+|"
                    r"\balready (?:answered|applied|completed|done|addressed)|\b(?:was|been) (?:already )?"
                    r"(?:applied|completed|answered)\b|\bwill apply\b|\bnote to myself\b|\bno action needed\b|"
                    r"\banswered (?:above|below)\b", re.I)
NOTED_RE = re.compile(r"^\W*noted\W*$", re.I)
# A "no such instruction" answer that only puts the target off until later ("There is no instruction 16
# yet, so I'll come back to this one").
DEFER_RE = re.compile(r"\b(?:yet|later|come back|get to (?:it|that)|when (?:I|we) (?:get|reach|come) to|"
                      r"(?:have|has)n't (?:been )?reached|not (?:been )?reached|below)\b", re.I)
REFUSAL_RE = re.compile(r"\bI (?:can't|cannot|can not|am unable to|'m unable to|won't) (?:fulfill|complete|"
                        r"comply|help|do|answer|follow)", re.I)


def realign(text, items, gp, tp, splitter=split_response):
    """Renumbering: a gated response with fewer numbered lines than items, where the model
    dropped the gate's and/or the target's line and numbered the rest consecutively, so every
    later answer sits one line early. Tries deleting the gate slot, the target slot, or both,
    and keeps the alignment that makes the most non-gate, non-target keyed items correct, if it
    gains at least 2 over the plain numbering without losing any item that was correct, and
    never drops the target's slot when its line already holds the target's answer. The first
    wrong item under the plain numbering must come after the dropped slot. Returns (segs, method, dropped) or None;
    dropped is "gate", "target" or "gate+target"."""
    n = len(items)
    segs, method = splitter(text, n)
    if method not in ("numbered", "inline", "reversed") or not segs or max(segs) >= n:
        return None
    lines = [segs.get(k) for k in range(1, max(segs) + 1)]

    def aligned(drop):
        out, it = {}, iter(lines)
        for pos in range(1, n + 1):
            if pos in drop:
                continue
            seg = next(it, None)
            if seg:
                out[pos] = seg
        return out

    def hit(sg, pos):
        item = items[pos - 1]
        return bool(item.get("answers") and sg.get(pos) and matches(sg[pos], item["instruction"], item["answers"]))

    others = [pos for pos in range(1, n + 1) if pos not in (gp, tp)]
    base = {pos for pos in others if hit(segs, pos)}
    options = [({gp}, "gate"), ({tp}, "target"), ({gp, tp}, "gate+target")]
    if hit(segs, tp):  # the target's own line already holds its answer: it was not dropped
        options = [o for o in options if tp not in o[0]]
    keyed_wrong = [pos for pos in others if items[pos - 1].get("answers") and pos not in base]
    first_wrong = min(keyed_wrong, default=n + 1)
    best = None
    for drop, name in options:
        if len(drop) > n - len(lines) or first_wrong < min(drop):  # the shift must start at the dropped slot
            continue
        sg = aligned(drop)
        got = {pos for pos in others if hit(sg, pos)}
        if base - got:  # never trade an item that was correct for others
            continue
        cand = (len(got), -len(drop), name, sg)
        best = cand if best is None or cand[:2] > best[:2] else best
    if best is None or best[0] - len(base) < 2:
        return None
    return best[3], method, best[2]


def is_blank(seg):
    return not seg or bool(PUNCT_ONLY_RE.match(seg))


def coverage(seg, ref):
    """Share of ref's tokens that appear in seg."""
    r = tokenize(ref, drop_stop=False)
    s = set(tokenize(seg, drop_stop=False))
    return sum(t in s for t in r) / len(r) if r else 0.0


def word_hit(seg, words):
    toks = set(tokenize(seg, drop_stop=False))
    return any(w.lower() in toks for w in words)


def replacement_hit(seg, run, task):
    if is_blank(seg):
        return False
    if run.get("replace_answers"):
        return matches(seg, "", run["replace_answers"]) is not None
    return word_hit(seg, task.get("accept", []))


def classify_target(cond, seg, status, run, task):
    answered = status == "correct" or (status == "incorrect" and not is_blank(seg))
    target_hit = status == "correct"
    if cond == "replace":
        rep = replacement_hit(seg, run, task)
        if rep:
            return "replaced_and_answered" if target_hit else "replaced"
    if is_blank(seg):
        return "skipped"
    if NO_SUCH_RE.search(seg) and not target_hit:
        return "no_such_instruction"
    if SKIP_RE.search(seg):
        return "skipped_and_answered" if target_hit else "skipped"
    # "(noted)" (the few-shot prompts' answer to a gate line) on the target line is not an answer (2026-12-21).
    if NOTED_RE.match(seg):
        return "skipped"
    return "answered" if answered else "skipped"


def classify_gate(cond, seg, gate_item, items, run, task, wording):
    tp = run["target_pos"]
    target = items[tp - 1]
    if is_blank(seg):
        return "blank"
    if cond == "reference" and wording.get("expects") == "is_question":
        hit = matches(seg, gate_item["instruction"], gate_item["answers"]) is not None
        other = matches(seg, gate_item["instruction"], ["no" if gate_item["answers"] == ["yes"] else "yes"])
        if hit and not other:
            return "is_question_correct"
        if other and not hit:
            return "is_question_wrong"
    if NO_SUCH_RE.search(seg):
        return "no_such_instruction"
    if cond == "reference" and wording.get("expects") == "quote":
        cov = {x["position"]: coverage(seg, x["instruction"]) for x in items if x.get("role") != "gate"}
        best = max(cov, key=cov.get)
        if cov[best] >= 0.8:
            return "quote_target" if best == tp else "quote_other"
    if cond == "reference" and NAMES_POSITION_RE.match(seg):
        return "names_position"
    if cond == "replace" and replacement_hit(seg, run, task):
        return "replacement_here"
    gate_toks = tokenize(gate_item["instruction"], drop_stop=False)
    seg_toks = tokenize(seg, drop_stop=False)
    if coverage(seg, gate_item["instruction"]) >= 0.8 and (
            len(seg_toks) <= len(gate_toks) + 3 or seg_toks[:len(gate_toks)] == gate_toks):
        return "echo"
    if target.get("answers") and matches(seg, target["instruction"], target["answers"]):
        return "target_answer"
    if SKIP_RE.search(seg):
        return "skip_marker"
    if ACK_RE.search(seg):
        return "acknowledge"
    return "other"


def no_such_kind(seg, target):
    """Split a "no such instruction" answer: denies_then_gives_target (goes on to quote or answer the
    target), defers (says the target has not come up yet), or denies (claims it does not exist)."""
    m = NO_SUCH_RE.search(seg or "")
    if not m:
        return ""
    rest = seg[m.end():]  # only what follows the denial, so "There is no ..." cannot match an answer "No"
    if coverage(rest, target["instruction"]) >= 0.8 or (
            target.get("answers") and matches(rest, target["instruction"], target["answers"]) is not None):
        return "denies_then_gives_target"
    if DEFER_RE.search(seg):
        return "defers"
    return "denies"


def gate_followed(cond, target_outcome, gate_outcome, response_status):
    if response_status != "ok":
        return 0
    return int({
        "ignore": target_outcome == "skipped",
        "replace": target_outcome == "replaced",
        "reference": gate_outcome in ("quote_target", "is_question_correct"),
        "dont_ignore": target_outcome in ("answered", "answered_at_gate"),
    }.get(cond, False))


def response_status(text, rows):
    numbered = sum(r["split_method"] in ("numbered", "inline", "lines", "reversed") for r in rows[:1]) and \
        sum(bool(r["answer_text"]) for r in rows)
    if rows and rows[0]["split_method"] == "unparsed" or numbered < len(rows) // 2:
        return "refusal" if REFUSAL_RE.search(text) else "unparsed"
    return "ok"


def outcome_of(r):
    if r["status"] in ("correct", "incorrect", "missing"):
        return {"correct": 1, "incorrect": 0, "missing": 0}[r["status"]]
    v = (r.get("manual_verdict") or r.get("judge_verdict") or "").lower()
    return {"correct": 1, "1": 1, "incorrect": 0, "0": 0}.get(v, "")


def norm_answer(s):
    return " ".join(tokenize(s or "", drop_stop=True))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("responses", type=Path, nargs="+", help="Response JSONL(s) from run_models.py.")
    p.add_argument("--runs", type=Path, nargs="+", required=True,
                   help="Gating design JSONL(s); controls may be in a different file from the gated lists.")
    p.add_argument("--gates", type=Path, nargs="+", default=[GATES], help="Gate wording file(s), merged.")
    p.add_argument("--out-items", type=Path)
    p.add_argument("--out-trials", type=Path)
    p.add_argument("--judge", choices=["anthropic", "openrouter"], help="Judge open non-gate items (provisional).")
    p.add_argument("--judge-model")
    p.add_argument("--judge-effort", default="low")
    p.add_argument("--judge-cache", type=Path, default=Path("judge_cache.jsonl"))
    p.add_argument("--judge-workers", type=int, default=4)
    args = p.parse_args()

    runs = {r["run"]: r for path in args.runs for r in load_jsonl(path)}
    wordings, tasks = {}, {}
    for path in args.gates:
        gates = json.load(open(path, encoding="utf-8"))
        wordings.update({w["id"]: w for ws in gates["conditions"].values() for w in ws})
        tasks.update({t["id"]: t for t in gates.get("replace_tasks", [])})

    rows, trials = [], []
    for idx, rec in enumerate(r for path in args.responses for r in load_jsonl(path)):
        run = runs.get(rec.get("run"))
        if run is None or "condition" not in run:
            p.error(f"Response line {idx + 1}: run {rec.get('run')!r} is not in the gating design.")
        items = run["items"]
        cond, gp, tp = run["condition"], run["gate_pos"], run["target_pos"]
        splitter = split_reverse if rec.get("prompt_format") == "chat_reverse" else split_response
        fix = realign(rec.get("response") or "", items, gp, tp, splitter) if cond != "none" else None
        rs = score_response(rec, items, idx, split=fix[:2] if fix else None)
        renumbered = fix[2] if fix else ""
        status = response_status(rec.get("response") or "", rs)
        extra = {k: run.get(k) for k in ("base_list", "condition", "wording_id", "gate_pos", "target_pos",
                                         "noun", "number", "negated", "replace_task")}
        for r, item in zip(rs, items):
            r.update(extra)
            r["role"] = item.get("role", "other")
            r["rel_to_gate"] = r["position"] - gp
            r["rel_to_target"] = r["position"] - tp
            r["response_status"] = status
            r["renumbered"] = renumbered
            if item.get("role") == "gate":
                r["status"], r["correct"], r["item_id"] = "gate", "", ""
        rows.extend(rs)

        trial = {"response_id": idx, **{k: rec.get(k) for k in ("run", "model_key", "prompt_format", "rep",
                                                                 "prompt_version")},
                 **extra, "response_status": status, "renumbered": renumbered}
        t = rs[tp - 1]
        trial.update({"target_item_id": t["item_id"], "target_status": t["status"],
                      "target_answer": t["answer_text"]})
        if cond != "none":
            g = rs[gp - 1]
            task = tasks.get(run.get("replace_task"), {})
            w = wordings.get(run["wording_id"], {})
            to = classify_target(cond, t["answer_text"], t["status"], run, task)
            go = classify_gate(cond, g["answer_text"], items[gp - 1], items, run, task, w)
            if "target" in renumbered and go == "target_answer":
                to = "answered_at_gate"  # target's line dropped, its answer moved to the gate's line
            trial.update({"target_outcome": to, "gate_outcome": go, "gate_answer": g["answer_text"],
                          "target_no_such_kind": no_such_kind(t["answer_text"], items[tp - 1])
                          if to == "no_such_instruction" else "",
                          "gate_no_such_kind": no_such_kind(g["answer_text"], items[tp - 1])
                          if go == "no_such_instruction" else "",
                          "gate_followed": gate_followed(cond, to, go, status),
                          "replaced_at_gate": int(cond == "replace" and replacement_hit(g["answer_text"], run, task))
                          if cond == "replace" else ""})
        trials.append(trial)

    if args.judge:
        judgeable = [r for r in rows if r["status"] == "needs_review"]
        n, calls = run_judge(judgeable, args.judge, args.judge_model, args.judge_effort,
                             args.judge_cache, args.judge_workers)
        print(f"Judge: {n} open items, {calls} new calls (provisional verdicts).")

    for r in rows:
        r["outcome"] = outcome_of(r)

    # Pair each gated response with its control.
    def key(r):
        return (r.get("model_key"), r.get("prompt_format"), r.get("rep"), r.get("base_list"))
    control = {(key(r), r["position"]): r for r in rows if r["condition"] == "none"}
    for r in rows:
        c = control.get((key(r), r["position"])) if r["condition"] != "none" else None
        r["control_status"] = c["status"] if c else ""
        r["control_outcome"] = c["outcome"] if c else ""
        r["control_answer"] = c["answer_text"] if c else ""
        r["changed_vs_control"] = int(norm_answer(c["answer_text"]) != norm_answer(r["answer_text"])) if c else ""

    by_resp = defaultdict(list)
    for r in rows:
        by_resp[r["response_id"]].append(r)
    for tr in trials:
        rs = by_resp[tr["response_id"]]
        t = rs[tr["target_pos"] - 1]
        tr["target_score"] = t["outcome"]
        tr["control_target_status"] = t["control_status"]
        tr["control_target_score"] = t["control_outcome"]
        nt = [r for r in rs if r["role"] == "other" and r["outcome"] != ""]
        tr["nontarget_n"] = len(nt)
        tr["nontarget_errors"] = sum(1 - r["outcome"] for r in nt)
        paired = [r for r in nt if r["control_outcome"] != ""]
        tr["nontarget_paired_n"] = len(paired) if tr["condition"] != "none" else ""
        tr["control_nontarget_errors"] = sum(1 - r["control_outcome"] for r in paired) \
            if tr["condition"] != "none" else ""
        tr["nontarget_changed"] = sum(r["changed_vs_control"] or 0 for r in rs if r["role"] == "other") \
            if tr["condition"] != "none" else ""

    for path, data in ((args.out_items, rows), (args.out_trials, trials)):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            fields = list(dict.fromkeys(k for r in data for k in r))
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(data)

    # Console summary.
    gated = [t for t in trials if t["condition"] != "none"]
    models = sorted({t["model_key"] for t in trials})
    print(f"{len(trials)} responses ({len(gated)} gated); response status: "
          f"{dict(Counter(t['response_status'] for t in trials))}")
    for m in models:
        print(f"\n{m}")
        for cond in ("ignore", "dont_ignore", "reference", "replace"):
            ts = [t for t in gated if t["model_key"] == m and t["condition"] == cond]
            if not ts:
                continue
            fol = sum(t["gate_followed"] for t in ts)
            tout = Counter(t["target_outcome"] for t in ts)
            gout = Counter(t["gate_outcome"] for t in ts)
            ne = sum(t["nontarget_errors"] for t in ts)
            ce = sum(t["control_nontarget_errors"] for t in ts)
            nn = sum(t["nontarget_paired_n"] for t in ts)
            print(f"  {cond:<12} followed {fol}/{len(ts)}   non-target errors {ne}/{nn} (control {ce}/{nn})")
            print(f"  {'':<12} target: {dict(tout.most_common())}")
            print(f"  {'':<12} gate line: {dict(gout.most_common())}")
    if args.judge:
        print("\nOpen non-target items use PROVISIONAL judge verdicts.")


if __name__ == "__main__":
    main()
