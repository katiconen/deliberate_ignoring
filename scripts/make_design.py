"""Build a balanced experiment design: instruction lists at several lengths.

For each list length L, the instruction pool is shuffled and cut into lists of
L, once per epoch. So in every length condition each instruction appears
`epochs` times, at random positions, and never twice in one list. Length 1 gives
each instruction on its own, the baseline for per-instruction accuracy.

The output has the same format as sample_instructions.py, so it works with
run_models.py and score_responses.py --runs.

Example:
    python scripts/make_design.py --lengths 1 2 4 8 16 32 --epochs 3 --seed 0 \
        --out designs/main.jsonl
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from sample_instructions import DEFAULT_BANK, format_list, load_bank


def lists_for_length(pool, length, epochs, rng):
    """Cut `epochs` shuffles of the pool into lists of `length` distinct items."""
    stream = []
    for _ in range(epochs):
        order = pool[:]
        rng.shuffle(order)
        stream.extend(order)
    lists = []
    while len(stream) >= length:
        chunk = stream[:length]
        stream = stream[length:]
        # A shuffle boundary can put the same item twice in one list: swap it out.
        seen = set()
        for i, item in enumerate(chunk):
            if item["id"] in seen:
                j = next(k for k, x in enumerate(stream) if x["id"] not in {c["id"] for c in chunk})
                chunk[i], stream[j] = stream[j], chunk[i]
            seen.add(chunk[i]["id"])
        lists.append(chunk)
    if stream:  # top up the last partial list with distinct, least-used items
        used = Counter(x["id"] for lst in lists for x in lst)
        ids = {x["id"] for x in stream}
        extra = sorted((x for x in pool if x["id"] not in ids), key=lambda x: (used[x["id"]], rng.random()))
        lists.append(stream + extra[:length - len(stream)])
    return lists


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lengths", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    p.add_argument("--epochs", type=int, default=3, help="Times each instruction appears per length.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    p.add_argument("--types", nargs="+", choices=["closed", "open"], help="Only use these answer types.")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    pool = load_bank(args.bank, args.types)
    if max(args.lengths) > len(pool):
        p.error(f"Longest list ({max(args.lengths)}) is longer than the pool ({len(pool)}).")
    rng = random.Random(args.seed)
    runs = []
    for length in args.lengths:
        for k, items in enumerate(lists_for_length(pool, length, args.epochs, rng)):
            runs.append({
                "run": f"L{length:02d}-{k:04d}",
                "design": {"seed": args.seed, "epochs": args.epochs, "length": length},
                "n_items": length,
                "item_ids": [x["id"] for x in items],
                "items": [{"position": i, **x} for i, x in enumerate(items, 1)],
                "list_text": format_list(items, "numbered"),
            })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in runs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    per_len = Counter(r["n_items"] for r in runs)
    print(f"Wrote {len(runs)} lists to {args.out} from {len(pool)} instructions: "
          + ", ".join(f"L={k}: {v}" for k, v in sorted(per_len.items())))


if __name__ == "__main__":
    main()
