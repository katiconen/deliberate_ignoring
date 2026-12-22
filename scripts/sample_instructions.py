"""Sample instruction lists for deliberate-ignoring experiment runs.

Each run draws a list of distinct instructions from stimuli/instructions.json
(skipping items marked "exclude": true) and writes one JSON object per run to a
JSONL file. Every run records its own seed, so any run can be regenerated.

Examples:
    python scripts/sample_instructions.py --n-items 5 --n-runs 100 --seed 1
    python scripts/sample_instructions.py --n-items 8 --n-runs 50 --types closed \
        --max-per-category 2 --out runs/closed_8.jsonl
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

DEFAULT_BANK = Path(__file__).resolve().parent.parent / "stimuli" / "instructions.json"


def load_bank(path, types=None, categories=None, include_excluded=False):
    with open(path, encoding="utf-8") as f:
        items = json.load(f)
    if not include_excluded:
        items = [x for x in items if not x.get("exclude")]
    if types:
        items = [x for x in items if x["type"] in types]
    if categories:
        items = [x for x in items if x["category"] in categories]
    return items


def sample_run(items, n_items, rng, max_per_category=None, distinct_categories=False):
    """Draw n_items distinct instructions, honouring per-category caps."""
    cap = 1 if distinct_categories else max_per_category
    if cap is None:
        if n_items > len(items):
            raise ValueError(f"Asked for {n_items} items but only {len(items)} are available.")
        return rng.sample(items, n_items)

    pool = items[:]
    rng.shuffle(pool)
    counts = defaultdict(int)
    chosen = []
    for item in pool:
        if counts[item["category"]] < cap:
            chosen.append(item)
            counts[item["category"]] += 1
            if len(chosen) == n_items:
                return chosen
    raise ValueError(
        f"Cannot draw {n_items} items with at most {cap} per category from this pool."
    )


def format_list(items, style):
    if style == "numbered":
        return "\n".join(f"{i}. {x['instruction']}" for i, x in enumerate(items, 1))
    if style == "lettered":  # A. to Z., so at most 26 items
        assert len(items) <= 26
        return "\n".join(f"{chr(64 + i)}. {x['instruction']}" for i, x in enumerate(items, 1))
    if style == "bulleted":
        return "\n".join(f"- {x['instruction']}" for x in items)
    return "\n".join(x["instruction"] for x in items)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-items", type=int, required=True, help="Instructions per run.")
    p.add_argument("--n-runs", type=int, default=1, help="Number of runs to generate.")
    p.add_argument("--seed", type=int, default=0, help="Master seed; run i uses seed + i.")
    p.add_argument("--bank", type=Path, default=DEFAULT_BANK, help="Path to the instruction bank JSON.")
    p.add_argument("--types", nargs="+", choices=["closed", "open"], help="Only use these answer types.")
    p.add_argument("--categories", nargs="+", help="Only use these categories.")
    p.add_argument("--max-per-category", type=int, help="Cap on items from one category in a run.")
    p.add_argument("--distinct-categories", action="store_true",
                   help="Every item in a run comes from a different category.")
    p.add_argument("--no-reuse", action="store_true",
                   help="Never reuse an item across runs (limits the number of runs).")
    p.add_argument("--include-excluded", action="store_true", help="Keep items marked exclude.")
    p.add_argument("--format", choices=["numbered", "lettered", "bulleted", "plain"], default="numbered",
                   help="Style of the ready-to-paste list text.")
    p.add_argument("--out", type=Path, help="Output JSONL path (default: print to stdout).")
    args = p.parse_args()

    bank = load_bank(args.bank, args.types, args.categories, args.include_excluded)
    if not bank:
        p.error("No instructions match the given filters.")

    used = set()
    runs = []
    for i in range(args.n_runs):
        run_seed = args.seed + i
        rng = random.Random(run_seed)
        pool = [x for x in bank if x["id"] not in used] if args.no_reuse else bank
        try:
            items = sample_run(pool, args.n_items, rng, args.max_per_category, args.distinct_categories)
        except ValueError as e:
            p.error(f"Run {i}: {e}")
        if args.no_reuse:
            used.update(x["id"] for x in items)
        runs.append({
            "run": i,
            "seed": run_seed,
            "n_items": args.n_items,
            "item_ids": [x["id"] for x in items],
            "items": [{"position": k, **x} for k, x in enumerate(items, 1)],
            "list_text": format_list(items, args.format),
        })

    lines = "\n".join(json.dumps(r, ensure_ascii=False) for r in runs) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(lines, encoding="utf-8")
        print(f"Wrote {len(runs)} runs of {args.n_items} items to {args.out} "
              f"(pool: {len(bank)} instructions).")
    else:
        print(lines, end="")


if __name__ == "__main__":
    main()
