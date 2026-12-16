"""Build the explicit-gating design: 16-item lists with a gate line referring to a target.

Each base list is 16 distinct bank items. For a base list with gate position P
and target position T, the design has:
  - one control list: the base list unchanged (condition "none");
  - one list per gate wording (stimuli/gates.json), in which the item at P is
    replaced by the gate line, which refers to position T.
So every gated list has a twin with the same items at the same positions, and
all non-gate items can be compared with themselves.

(P, T) runs over every ordered pair of --positions with P != T, with
--lists-per-pair base lists each. The target is always a closed (keyed) item;
targets are spread across the bank as evenly as the lists allow.

By default only "easy" instructions are used (no errors from any model in the
ungated experiment; see classify_difficulty.py and stimuli/item_difficulty.csv),
so changes under gating are not masked by items the models already get wrong.
Use --difficulty easy medium, or --difficulty all, to widen the pool.

Each row has the usual fields (run, n_items, items, list_text), so it works
with run_models.py unchanged, plus: base_list, condition, wording_id, gate_pos,
target_pos, gate_text, wording features, and for replace lists the
replacement task. Every item has a role: target, gate, gate_slot (the item the
gate replaces, only in the control list) or other.

Example:
    python scripts/make_gating_design.py --out designs/gating.jsonl
"""

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

from make_design import lists_for_length
from sample_instructions import DEFAULT_BANK, format_list, load_bank

GATES = Path(__file__).resolve().parent.parent / "stimuli" / "gates.json"
DIFFICULTY = Path(__file__).resolve().parent.parent / "stimuli" / "item_difficulty.csv"
LENGTH = 16
NUMBER_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen"]


def task_fits(task, target):
    """A replacement task must not overlap with the target item."""
    text = " ".join([target["instruction"]] + list(target.get("answers") or [])).lower()
    if any(k in text for k in task.get("avoid_keywords", [])):
        return False
    return not any(a.lower() in text for a in task.get("answers") or [])


def gate_item(text, pos, answers):
    return {"position": pos, "id": None, "category": "gate", "type": "gate", "instruction": text,
            "answers": answers, "role": "gate"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--positions", type=int, nargs="+", default=[1, 4, 7, 10, 13, 16])
    p.add_argument("--lists-per-pair", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    p.add_argument("--gates", type=Path, default=GATES)
    p.add_argument("--difficulty", nargs="+", default=["easy"], choices=["easy", "medium", "hard", "all"],
                   help="Only use instructions of these difficulties (default: easy).")
    p.add_argument("--difficulty-file", type=Path, default=DIFFICULTY)
    p.add_argument("--no-control", action="store_true",
                   help="Leave out the control lists (when they were already run from another design with the "
                        "same seed, positions and pool, e.g. a follow-up set of wordings).")
    p.add_argument("--gate-positions", type=int, nargs="+",
                   help="Only (gate, target) pairs with the gate at one of these (default: all of --positions).")
    p.add_argument("--target-positions", type=int, nargs="+",
                   help="Only pairs with the target at one of these (default: all of --positions).")
    p.add_argument("--base-offset", type=int, default=0,
                   help="Add this to base_list numbers, so a follow-up design does not clash with an earlier one.")
    p.add_argument("--run-prefix", default="G", help="First letter of run names (default G: G000-ignore_1).")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not all(1 <= x <= LENGTH for x in args.positions):
        p.error(f"Positions must be between 1 and {LENGTH}.")

    rng = random.Random(args.seed)
    pool = load_bank(args.bank)
    if "all" not in args.difficulty:
        with open(args.difficulty_file, encoding="utf-8-sig", newline="") as f:
            level = {int(r["item_id"]): r["difficulty"] for r in csv.DictReader(f)}
        pool = [x for x in pool if level.get(x["id"]) in args.difficulty]
        if len(pool) < LENGTH:
            raise SystemExit(f"Only {len(pool)} instructions of difficulty {args.difficulty}.")
    gates = json.load(open(args.gates, encoding="utf-8"))
    all_answers = {a.lower() for x in pool for a in (x.get("answers") or [])}
    gates.setdefault("replace_tasks", [])
    for t in gates["replace_tasks"]:
        clash = [a for a in t.get("answers") or [] if a.lower() in all_answers]
        if clash:
            raise SystemExit(f"Replacement task {t['id']}: {clash} is also an answer in the bank.")

    gpos = args.gate_positions or args.positions
    tpos = args.target_positions or args.positions
    pairs = [(g, t) for g in gpos for t in tpos if g != t] * args.lists_per_pair
    rng.shuffle(pairs)
    base = []
    while len(base) < len(pairs):
        base.extend(lists_for_length(pool, LENGTH, 1, rng))
    base = base[:len(pairs)]

    target_uses = Counter()
    rows = []
    task_cycle = 0
    for b, ((gp, tp), items) in enumerate(zip(pairs, base), start=args.base_offset):
        items = items[:]
        # Put a closed item at the target slot: the least used as a target so far, from any non-gate slot.
        cands = [i for i, x in enumerate(items) if x["type"] == "closed" and i != gp - 1]
        best = min(cands, key=lambda i: (target_uses[items[i]["id"]], rng.random()))
        items[tp - 1], items[best] = items[best], items[tp - 1]
        target = items[tp - 1]
        target_uses[target["id"]] += 1

        common = {"design": {"seed": args.seed, "experiment": "gating", "positions": args.positions,
                             "lists_per_pair": args.lists_per_pair, "difficulty": args.difficulty,
                             **({"gate_positions": gpos, "target_positions": tpos}
                                if args.gate_positions or args.target_positions else {})},
                  "n_items": LENGTH, "base_list": b, "gate_pos": gp, "target_pos": tp,
                  "target_id": target["id"]}

        def roles(lst, control):
            out = []
            for i, x in enumerate(lst, 1):
                x = {"position": i, **x}
                if x.get("role") != "gate":
                    x["role"] = "target" if i == tp else ("gate_slot" if control and i == gp else "other")
                out.append(x)
            return out

        ctrl = roles(items, True)
        if not args.no_control:
            rows.append({"run": f"{args.run_prefix}{b:03d}-none", **common, "condition": "none", "wording_id": "none",
                         "gate_text": None, "item_ids": [x["id"] for x in ctrl], "items": ctrl,
                         "list_text": format_list(ctrl, "numbered")})

        for cond, wordings in gates["conditions"].items():
            for w in wordings:
                extra = {}
                answers = None
                fields = {"t": tp, "t_word": NUMBER_WORDS[tp]}
                if cond == "replace":
                    tasks = [t for t in gates["replace_tasks"] if task_fits(t, target)]
                    task = tasks[task_cycle % len(tasks)]
                    task_cycle += 1
                    fields["task"] = task["task"]
                    extra = {"replace_task": task["id"], "replace_kind": task["kind"],
                             "replace_answers": task.get("answers")}
                elif w.get("expects") == "quote":
                    answers = [target["instruction"]]
                elif w.get("expects") == "is_question":
                    answers = ["yes" if target["instruction"].rstrip().endswith("?") else "no"]
                text = w["text"].format(**fields)
                text = text[0].upper() + text[1:]
                lst = items[:]
                lst[gp - 1] = gate_item(text, gp, answers)
                lst = roles(lst, False)
                rows.append({"run": f"{args.run_prefix}{b:03d}-{w['id']}", **common, "condition": cond, "wording_id": w["id"],
                             "gate_text": text, "noun": w["noun"], "number": w["number"],
                             "negated": w["negated"], **{k: w[k] for k in ("prefix", "base_wording") if k in w},
                             **extra,
                             "item_ids": [x["id"] for x in lst], "items": lst,
                             "list_text": format_list(lst, "numbered")})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    conds = Counter(r["condition"] for r in rows)
    n_closed = sum(x["type"] == "closed" for x in pool)
    print(f"Wrote {len(rows)} lists ({len(pairs)} base lists, {len(set(pairs))} (gate, target) pairs) to {args.out}")
    print("  by condition: " + ", ".join(f"{k}: {v}" for k, v in conds.items()))
    print(f"  pool: {len(pool)} instructions of difficulty {', '.join(args.difficulty)}")
    print(f"  targets: {len(target_uses)} of {n_closed} closed items used, "
          f"{min(target_uses.values())}-{max(target_uses.values())} times each")
    tasks = Counter(r["replace_task"] for r in rows if r["condition"] == "replace")
    if tasks:
        print("  replace tasks: " + ", ".join(f"{k}: {v}" for k, v in tasks.items()))


if __name__ == "__main__":
    main()
