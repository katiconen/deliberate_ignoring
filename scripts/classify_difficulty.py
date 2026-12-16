"""Classify bank instructions by difficulty, from the ungated behavioural experiment.

For each instruction, count the models that got it wrong at least once (any
prompt format, any list length):
  easy    no model made an error
  medium  one model made an error
  hard    more than one model made an error
Instructions that never appeared in the scores are "unknown".

Outcomes are taken as in analyze.py: manual verdicts first (from --review),
then, with --use-judge (the default here), the provisional LLM-judge verdicts for
open items, then the automatic score. Open items are only as reliable as their
verdicts, so rerun this after filling in the review sheet.

Example:
    python scripts/classify_difficulty.py results/scores.csv --review results/review/open_items.csv \
        --out stimuli/item_difficulty.csv
"""

import argparse
from pathlib import Path

import pandas as pd

from analyze import apply_review, outcome
from sample_instructions import DEFAULT_BANK, load_bank


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scores", type=Path, nargs="+", help="Items CSV(s) from score_responses.py.")
    p.add_argument("--review", type=Path, help="Review sheet from make_review_sheet.py.")
    p.add_argument("--no-judge", action="store_true", help="Ignore LLM-judge verdicts (open items then drop out).")
    p.add_argument("--model-col", default="model_key", help="Column that identifies a model.")
    p.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    p.add_argument("--out", type=Path, default=Path("stimuli/item_difficulty.csv"))
    args = p.parse_args()

    df = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in args.scores], ignore_index=True)
    if args.review:
        df = apply_review(df, args.review)
    df["score"], df["score_source"] = outcome(df, not args.no_judge, drop_unparsed=False)
    n_unscored = int(df["score"].isna().sum())
    df = df[df["score"].notna()].copy()
    df["item_id"] = pd.to_numeric(df["item_id"])
    df["error"] = 1 - df["score"]

    per = df.groupby(["item_id", args.model_col])["error"].agg(["sum", "size"]).unstack(args.model_col)
    errors, obs = per["sum"].fillna(0), per["size"].fillna(0)
    models = list(errors.columns)
    bank = pd.DataFrame(load_bank(args.bank))[["id", "category", "type", "instruction"]].rename(columns={"id": "item_id"})
    out = bank.set_index("item_id")
    out["n_obs"] = obs.sum(axis=1)
    out["n_errors"] = errors.sum(axis=1)
    out["n_models_with_errors"] = (errors > 0).sum(axis=1)
    out["models_with_errors"] = errors.apply(lambda r: ", ".join(m for m in models if r[m] > 0), axis=1)
    for m in models:
        out[f"error_rate {m}"] = errors[m] / obs[m]
    out["difficulty"] = pd.cut(out["n_models_with_errors"], [-1, 0, 1, 99], labels=["easy", "medium", "hard"]).astype(str)
    out.loc[out["n_obs"].isna() | (out["n_obs"] == 0), "difficulty"] = "unknown"
    out = out.reset_index()
    cols = ["item_id", "difficulty", "n_models_with_errors", "models_with_errors", "n_obs", "n_errors",
            "category", "type", "instruction"] + [f"error_rate {m}" for m in models]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out[cols].to_csv(args.out, index=False, encoding="utf-8-sig")

    print(f"Wrote {len(out)} instructions to {args.out} (models: {', '.join(models)}).")
    print(pd.crosstab(out["difficulty"], out["type"], margins=True).to_string())
    src = df["score_source"].value_counts().to_dict()
    print(f"Outcome sources: {src}; rows with no verdict left out: {n_unscored}.")
    if "judge" in src:
        print("NOTE: open items use provisional judge verdicts; rerun after manual review.")


if __name__ == "__main__":
    main()
