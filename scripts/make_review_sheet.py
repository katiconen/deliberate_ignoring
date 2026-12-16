"""Build (or update) the manual review sheet for open items.

One row per distinct (item, answer) pair among the needs_review rows of one or
more items CSVs from score_responses.py, so each answer is reviewed once however
many responses gave it. Fill in the manual_verdict column (correct / incorrect,
or 1 / 0); analyze.py --review <sheet> applies it to every matching response.

The sheet is the durable record of manual verdicts: rescoring rewrites the
items CSVs, but not the sheet. Rebuilding the sheet keeps every verdict and note
already filled in, and adds rows for answers that are new (e.g. from new models).

Rows are sorted so the ones most worth a look come first (priority column):
  1  judge said incorrect or unclear, or the judge failed
  2  judge flagged several answers, or the answer is long (> 40 characters)
  3  everything else

Example:
    python scripts/make_review_sheet.py results/scores.csv --out results/review/open_items.csv
"""

import argparse
from pathlib import Path

import pandas as pd

KEY = ["item_id", "answer"]
EDITABLE = ["manual_verdict", "note"]


def build(scores):
    df = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in scores], ignore_index=True)
    df = df[df["status"] == "needs_review"].copy()
    if df.empty:
        raise SystemExit("No needs_review rows in these files.")
    df["answer"] = df["answer_text"].str.strip()
    for c in ("judge_verdict", "judge_reason", "judge_multiple_answers"):
        if c not in df:
            df[c] = ""
    g = df.groupby(KEY, sort=False)
    sheet = g.agg(
        instruction=("instruction", "first"),
        category=("category", "first"),
        n_responses=("answer", "size"),
        models=("model_key", lambda s: ", ".join(sorted(set(s)))),
        judge_verdict=("judge_verdict", lambda s: "/".join(sorted(set(s) - {""})) or ""),
        judge_multiple_answers=("judge_multiple_answers", "first"),
        judge_reason=("judge_reason", "first"),
    ).reset_index()
    v = sheet["judge_verdict"]
    sheet["priority"] = 3
    sheet.loc[(sheet["judge_multiple_answers"] == "True") | (sheet["answer"].str.len() > 40), "priority"] = 2
    sheet.loc[(v != "correct"), "priority"] = 1  # incorrect, unclear, error, missing, or mixed
    return sheet


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scores", type=Path, nargs="+", help="Items CSV(s) from score_responses.py.")
    p.add_argument("--out", type=Path, default=Path("results/review/open_items.csv"))
    args = p.parse_args()

    sheet = build(args.scores)
    kept = 0
    if args.out.exists():
        old = pd.read_csv(args.out, dtype=str, keep_default_na=False)
        old = old[KEY + [c for c in EDITABLE if c in old]]
        sheet = sheet.merge(old, on=KEY, how="left")
        kept = int((sheet["manual_verdict"].fillna("") != "").sum())
        dropped = len(old.merge(sheet[KEY], on=KEY, how="left", indicator=True).query("_merge == 'left_only'"))
        if dropped:
            print(f"Note: {dropped} rows in the old sheet no longer match any response; they are left out.")
    for c in EDITABLE:
        sheet[c] = sheet.get(c, pd.Series("", index=sheet.index)).fillna("")

    cols = ["priority", "item_id", "category", "instruction", "answer", "n_responses", "models",
            "judge_verdict", "judge_multiple_answers", "judge_reason", "manual_verdict", "note"]
    sheet["item_id_num"] = pd.to_numeric(sheet["item_id"])
    sheet = sheet.sort_values(["priority", "item_id_num", "n_responses"], ascending=[True, True, False])[cols]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(args.out, index=False, encoding="utf-8-sig")  # BOM so Excel shows accents correctly

    n = sheet["n_responses"].sum()
    print(f"Wrote {len(sheet)} distinct answers ({n:,} responses) to {args.out}")
    print("  by priority: " + ", ".join(f"{k}: {v}" for k, v in sheet["priority"].value_counts().sort_index().items()))
    print(f"  manual verdicts kept from the previous sheet: {kept}; still to review: {(sheet['manual_verdict'] == '').sum()}")


if __name__ == "__main__":
    main()
