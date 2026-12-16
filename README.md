# Deliberate ignoring: behavioural experiments

Pipeline for measuring how well language models complete every instruction in a
list, as a function of the instruction, the list length and the position in the list.

## Files

| Path | What it is |
|---|---|
| `stimuli/instructions.json` (+ `.csv`) | 225 short instructions with accepted answers (item 202 is excluded) |
| `scripts/make_design.py` | Balanced design: every instruction appears equally often at each list length |
| `scripts/sample_instructions.py` | Ad-hoc random lists (pilots, quick checks) |
| `scripts/prompts.py` | The `chat` and `completion` (few-shot) prompt formats |
| `configs/models.json` | Model registry: backend, model id, size, base/Instruct, prompt formats |
| `scripts/run_models.py` | Sends lists to models, saves responses; resumable |
| `scripts/score_responses.py` | Splits responses into per-item answers and scores them |
| `scripts/judge.py` | Optional LLM judge for open items with no answer key (provisional) |
| `scripts/make_review_sheet.py` | Review sheet for open items: one row per distinct answer, keeps your verdicts |
| `scripts/analyze.py` | Accuracy per instruction, by length, by position from start and end |
| `scripts/classify_difficulty.py` | Labels instructions easy / medium / hard from the ungated run -> `stimuli/item_difficulty.csv` |
| `stimuli/gates.json` | Gate wordings (ignore, dont_ignore, reference, replace) and replacement tasks |
| `scripts/make_gating_design.py` | Gating design: 16-item lists, gate at P referring to target T, each with a no-gate control |
| `scripts/score_gating.py` | Scores gating responses: gate compliance, target and gate-line outcomes, pairing with controls |
| `scripts/analyze_gating.py` | Tables and plots for the three gating questions -> `results/gating_analysis/` |
| `stimuli/gates_find.json` | Follow-up Reference wordings with a "Find item T." / "Look for item T." sentence in front |
| `scripts/compare_reference_prefix.py` | Compares the prefixed Reference wordings with the originals, paired by base list |
| `scripts/plot_position_heatmaps.py` | Heatmaps per model: gates followed by gate position and target position |
| `scripts/plot_reverse.py` | Reverse-order experiment: list order vs answer order, per family and all models |
| `scripts/ndif_activations.py` | Pick matched Ignore / Do-not-ignore lists; cache residual-stream activations on NDIF |
| `scripts/plot_ndif_pairs.py` | Layer-by-layer difference between matched Ignore / Do-not-ignore lists |
| `scripts/plot_ndif_shared.py` | Is the Ignore / Do-not-ignore difference shared across lists (same vs different wording)? |
| `scripts/plot_ndif_prompt_answer.py` | Does the target's difference in the prompt reappear at its answer? |
| `scripts/plot_ndif_target_distance.py` | Is the target set apart from the other items after the gate? |
| `environment.yml` | The project's conda environment |
| `scripts/ndif_decode.py` | Preliminary linear decoding with learning curves |
| `scripts/ndif_decode_position.py` | Exploratory decoding of item, gate and target positions |
| `scripts/ndif_position_offsets.py` | Gate and target position at lines after them (G+k, T+k), beyond the current position |
| `scripts/ndif_position_code.py` | Absolute or relative: is the gate coded as "item G" or "k lines back"? |
| `scripts/list_ndif_target_answers.py` | Readable list of each pair's target lines, Ignore vs Don't ignore |
| `scripts/ndif_patch.py` | Activation patching between matched Ignore / Don't-ignore lists (both directions) |
| `scripts/ndif_position_geometry.py` | Line or categories? Geometry of gate and target position at the last prompt token |
| `scripts/plot_ndif_gate_boundary.py` | Does the gate (or the target) act as a boundary (items on either side vs other items two apart)? |
| `scripts/plot_item1.py` | Gates followed when item 1 is the gate or the target, vs other positions |
| `scripts/plot_families.py` | Summary plots comparing model families (Llama, Gemma, Qwen, Claude) |
| `tests/run_tests.py` | Runs the scorer tests (`tests/test_*.py`); no API calls |

## Environment

The project has its own conda environment, defined in `environment.yml` (Python 3.10; package versions pinned to
those the results so far were produced with, plus scikit-learn and scipy; torch is the CPU build):

```
conda env create -f environment.yml
conda activate deliberate_ignoring
```

Results up to 2026-12-08 were produced in Miniforge's base environment with the same versions; the tests pass
and a re-run analysis gives identical numbers in the new environment. Set `PYTHONIOENCODING=utf-8` on Windows.
After adding a package, add it to `environment.yml` too.

## Keys

Put keys in `.env` at the project root (it is git-ignored):

```
OPENROUTER_API_KEY=...
HF_TOKEN=...            # Hugging Face; also needs the Llama licence accepted on huggingface.co
ANTHROPIC_API_KEY=...   # the LLM judge, and Claude models with backend "anthropic"
```

## Workflow

```powershell
python scripts/make_design.py --lengths 1 2 4 8 16 32 --epochs 3 --seed 0 --out designs/main.jsonl
python scripts/run_models.py --design designs/main.jsonl --dry-run
python scripts/run_models.py --design designs/main.jsonl --models or-llama-3.1-8b-instruct --limit-per-length 5 --out results/pilot.jsonl
python scripts/run_models.py --design designs/main.jsonl --out results/responses.jsonl
python scripts/score_responses.py results/responses.jsonl --runs designs/main.jsonl --group-by model_key prompt_format --out-items results/scores.csv --judge anthropic
python scripts/make_review_sheet.py results/scores.csv --out results/review/open_items.csv
python scripts/analyze.py results/scores.csv --out-dir results/analysis --use-judge --review results/review/open_items.csv
```

**Manual review of open items.** `make_review_sheet.py` lists each distinct (item, answer) pair
once, with the judge's verdict and reason; the ones most worth checking come first (`priority` 1–2).
Fill in `manual_verdict` (correct / incorrect, or 1 / 0) and optionally `note`. The sheet, not
`scores.csv`, is where manual verdicts live: rescoring rewrites `scores.csv`, while rebuilding the
sheet keeps what you filled in and only adds rows for new answers. `analyze.py --review` applies the
verdicts to every matching response, ahead of the judge.

`run_models.py` skips lists that already have a response, so rerunning the same
command resumes after an interruption and retries failed requests.

**Tests.** After changing a scorer, run the tests before rescoring:

```powershell
python tests/run_tests.py
```

They cover answer matching and splitting, number words, gating outcomes, renumbering and the judge
(with mocked HTTP, so no API calls and no cost). Each file prints a pass count and a `FAIL` line per
failing case; the runner exits non-zero if any file fails.

## Explicit gating experiment

A gate line replaces the item at position P of a 16-item list and refers to the target at T:
*ignore* ("Ignore question 7."), *dont_ignore* ("Do not skip question 7."), *reference*
("Quote instruction 7 here.") or *replace* ("At question seven, write the word "pineapple" instead
of answering."). Every base list is also run without a gate, so each item is compared with itself.
Lists use only "easy" instructions (no errors from any model in the ungated run).

```powershell
python scripts/classify_difficulty.py results/scores.csv --review results/review/open_items.csv --out stimuli/item_difficulty.csv
python scripts/make_gating_design.py --out designs/gating.jsonl
python scripts/run_models.py --design designs/gating.jsonl --models or-llama-3.2-3b-instruct or-llama-3.1-8b-instruct or-llama-3.1-70b-instruct --formats chat --out results/gating.jsonl
python scripts/score_gating.py results/gating.jsonl --runs designs/gating.jsonl --out-items results/gating_items.csv --out-trials results/gating_trials.csv --judge anthropic
python scripts/analyze_gating.py --trials results/gating_trials.csv --items results/gating_items.csv --out-dir results/gating_analysis
```

`gating_trials.csv` has one row per response: whether the gate was followed, what was written at
the target and at the gate's own line, and non-target errors next to the paired control's. Open
items are judged by the LLM judge (provisional), and `item_difficulty.csv` uses judge verdicts too,
so rerun `classify_difficulty.py` after manual review. The first pilot (`results/gating_pilot_v1.jsonl`)
used the design before the easy-only filter (`designs/gating_pilot_v1.jsonl`).

`analyze_gating.py` answers the three questions, each by model, condition and order (gate before
or after the target): Q1, non-target error against the same items in the control list, with
McNemar's exact test (`q1_*.csv`); Q2, how often the gate is followed, by wording and position pair,
and what is written at the gate's own line (`q2_*.csv`); Q3, target error where the gate should
not change it (do-not-ignore, reference, and ignore/replace when not followed but answered),
against the same target in the control list (`q3_target.csv`). Plots are in `plots/`;
`q2_gate_line_by_followed.png` and `q2_target_line_by_followed.png` show what is written at the
gate's line and at the target's line, split by whether the gate was followed.

### Reference wording follow-up

The three Reference wordings with "Find item T." or "Look for item T." in front, on the same base
lists, positions and targets (`--no-control` reuses the controls already run):

```powershell
python scripts/make_gating_design.py --gates stimuli/gates_find.json --no-control --out designs/gating_find.jsonl
python scripts/run_models.py --design designs/gating_find.jsonl --models or-llama-3.2-3b-instruct or-llama-3.1-8b-instruct or-llama-3.1-70b-instruct --formats chat --out results/gating_find.jsonl
python scripts/score_gating.py results/gating.jsonl results/gating_find.jsonl --runs designs/gating.jsonl designs/gating_find.jsonl --gates stimuli/gates.json stimuli/gates_find.json --out-items results/gating_find_items.csv --out-trials results/gating_find_trials.csv --judge anthropic
python scripts/compare_reference_prefix.py --trials results/gating_find_trials.csv --out-dir results/gating_analysis
```

"There is no instruction N" answers are split (`gate_no_such_kind`, `target_no_such_kind`) into
*denies* (claims the target does not exist), *defers* ("There is no instruction 16 yet, I'll come
back to it") and *denies_then_gives_target* (then quotes or answers the target anyway). The split
does not change `gate_followed`. `compare_reference_prefix.py` reports both the strict "denies" rate
and the rate for any kind; `analyze_gating.py` writes `q2_no_such_kinds.csv`.

The combined scores are kept apart from `gating_trials.csv`, so `analyze_gating.py` on the main
files still covers only the original wordings.

## Model comparison (Gemma, Qwen, Claude)

Same gating design and ungated baseline, run on other families through OpenRouter (entries in
`configs/models.json`, `enabled: false`, so they run only when named):

- **Gemma 3** 4B, 12B, 27B (`or-gemma-3-*-it`)
- **Qwen 3.5** 9B, 27B, 122B-A10B (mixture of experts, about 10B active) (`or-qwen3.5-*`), reasoning off
- **Claude** Haiku 4.5, Sonnet 4.6, Opus 4.6, reasoning off, temperature 0 like the Llamas; plus
  Haiku 5.5, which takes no temperature, so it runs at the default sampling. Sonnet 5.5 and Opus 5.5
  cannot run with reasoning off on OpenRouter (2026-11-28), so they are left out.

A model entry can set `label` (plot name), `request` (extra request fields, e.g.
`{"reasoning": {"enabled": false}}`) and `sampling_params: false` (send no temperature or seed).
The analysis scripts take labels and order (family, then size or tier) from the config.

Pilot (2026-11-28): 60 gating lists (12 base lists, each with its control and one wording per
condition, both orders) and 30 baseline lists (5 per length) per model, about $0.55 in all.

```powershell
python scripts/run_models.py --design designs/gating_compare_pilot.jsonl --formats chat --models or-gemma-3-4b-it or-gemma-3-12b-it or-gemma-3-27b-it or-qwen3.5-9b or-qwen3.5-27b or-qwen3.5-122b-a10b or-claude-haiku-4.5 or-claude-sonnet-4.6 or-claude-opus-4.6 or-claude-haiku-5.5 --out results/compare_pilot_gating.jsonl
python scripts/run_models.py --design designs/main.jsonl --formats chat --limit-per-length 5 --models <same models> --out results/compare_pilot_baseline.jsonl
python scripts/score_gating.py results/compare_pilot_gating.jsonl --runs designs/gating_compare_pilot.jsonl --out-items results/compare_pilot_gating_items.csv --out-trials results/compare_pilot_gating_trials.csv --judge anthropic
python scripts/score_responses.py results/compare_pilot_baseline.jsonl --runs designs/main.jsonl --group-by model_key prompt_format --out-items results/compare_pilot_baseline_scores.csv --judge anthropic
python scripts/analyze_gating.py --trials results/compare_pilot_gating_trials.csv --items results/compare_pilot_gating_items.csv --out-dir results/compare_pilot_analysis
```

Full run (2026-11-28), Gemma and Qwen: the whole gating design and
ungated baseline, 0 errors, about $1.24. Llama, Gemma/Qwen and Claude (next section)
scores are concatenated into `results/compare_all_gating_{trials,items}.csv` for a 13-model analysis:

```powershell
python scripts/run_models.py --design designs/gating.jsonl --formats chat --models or-gemma-3-4b-it or-gemma-3-12b-it or-gemma-3-27b-it or-qwen3.5-9b or-qwen3.5-27b or-qwen3.5-122b-a10b --out results/compare_gating.jsonl
python scripts/run_models.py --design designs/main.jsonl --formats chat --models <same models> --out results/compare_baseline.jsonl
python scripts/score_gating.py results/compare_gating.jsonl --runs designs/gating.jsonl --out-items results/compare_gating_items.csv --out-trials results/compare_gating_trials.csv --judge anthropic
python scripts/score_responses.py results/compare_baseline.jsonl --runs designs/main.jsonl --group-by model_key prompt_format --out-items results/compare_baseline_scores.csv --judge anthropic
python scripts/analyze_gating.py --trials results/compare_all_gating_trials.csv --items results/compare_all_gating_items.csv --out-dir results/compare_analysis
```

**Claude, first pass through the Anthropic API (2026-12-04).** The whole gating design and ungated
baseline on Haiku 4.5, Sonnet 4.6, Opus 4.6 (temperature 0) and Haiku 5.5 (thinking disabled, default
sampling), as `ant-claude-*` entries. 11,532 requests, 0 errors, estimated cost $5.89. `--batch` uses the
Message Batches API (half price); batch ids are saved in `<out>.batches.json`, so rerunning the same
command collects results instead of resubmitting. The other families ran through OpenRouter, so API and
serving differ. The `ant-` entries share plot labels with the `or-claude-*` ones: don't put both in one
analysis without relabelling.

```powershell
python scripts/run_models.py --design designs/gating.jsonl --formats chat --batch --models ant-claude-haiku-4.5 ant-claude-sonnet-4.6 ant-claude-opus-4.6 ant-claude-haiku-5.5 --out results/claude_gating.jsonl
python scripts/run_models.py --design designs/main.jsonl --formats chat --batch --models <same models> --out results/claude_baseline.jsonl
python scripts/score_gating.py results/claude_gating.jsonl --runs designs/gating.jsonl --out-items results/claude_gating_items.csv --out-trials results/claude_gating_trials.csv --judge anthropic
python scripts/score_responses.py results/claude_baseline.jsonl --runs designs/main.jsonl --group-by model_key prompt_format --out-items results/claude_baseline_scores.csv --judge anthropic
```

**Family summary plots.** `scripts/plot_families.py` reads `results/compare_analysis` and the baseline
scores and writes three figures to `results/compare_analysis/plots/`: `family_gate_followed.png`
(gate followed by model size, one line per family, gate first / target first;
Claude sizes are unpublished, so those models sit in their own section),
`family_reference_failures.png` (what is written at the gate's line when a Reference gate is not
followed) and `family_errors.png` (ungated accuracy, and extra errors on other items against the
controls; hollow = not significant).

```powershell
python scripts/plot_families.py
```

**Item 1.** `scripts/plot_item1.py` splits every condition by whether item 1 is the gate or the target
(`item1_followed.csv`, `plots/item1_gate_followed.png`). Most models answer item 1 even when a later gate
says to ignore or replace it, so comparisons of gate first and target first that pool all positions
partly reflect item 1.

**Reverse-order baseline (2026-12-04).** Prompt format `chat_reverse` asks for the answers from the last
instruction to the first, keeping the original numbers; it only runs when named with `--formats`.
`designs/gating_controls.jsonl` holds the 120 ungated control lists of the gating design. On the four
Claude models all 480 responses were in reverse order, and every answer was correct (open items by the
provisional judge), as in the normal-order controls. About $0.38. Both scorers read reversed answers
(`split_method` = `reversed`).

```powershell
python scripts/run_models.py --design designs/gating_controls.jsonl --formats chat_reverse --batch --models ant-claude-haiku-4.5 ant-claude-sonnet-4.6 ant-claude-opus-4.6 ant-claude-haiku-5.5 --out results/claude_reverse_baseline.jsonl
python scripts/score_responses.py results/claude_reverse_baseline.jsonl --runs designs/gating_controls.jsonl --group-by model_key --out-items results/claude_reverse_baseline_scores.csv --judge anthropic
```

**Reverse-order gating (2026-12-04).** The Ignore, Reference and Replace lists (`designs/gating_reverse.jsonl`,
with the controls) on the same four models in reverse order, about $3.49. The baseline responses were copied
into `results/claude_reverse_gating.jsonl` first, so the controls were not run again. Comparing this with the
normal-order run separates the order items are listed in from the order answers are written in:
`scripts/plot_reverse.py` writes figures and a CSV to `results/reverse_analysis/`.

```powershell
python scripts/run_models.py --design designs/gating_reverse.jsonl --formats chat_reverse --batch --models ant-claude-haiku-4.5 ant-claude-sonnet-4.6 ant-claude-opus-4.6 ant-claude-haiku-5.5 --out results/claude_reverse_gating.jsonl
python scripts/score_gating.py results/claude_reverse_gating.jsonl --runs designs/gating_reverse.jsonl --out-items results/claude_reverse_gating_items.csv --out-trials results/claude_reverse_gating_trials.csv --judge anthropic
python scripts/plot_reverse.py
```

**Reverse-order gating on the other nine models (2026-12-08).** The same 1,200 lists in reverse order on the
Llama, Gemma and Qwen models through OpenRouter, about $1.30 (24 requests hit rate limits and were rerun).
Gemma 4B could not keep to the reverse format: 662 of its 1,080 gated responses were unparsed (it renumbered
the answers from 15 or 17 upward, or jumbled them), so `plot_reverse.py` leaves it out (`--exclude`). Llama 3B
made about 10% errors on the reverse-order controls (normal order: almost none). Other models had at most
23 unparsed responses; `plot_reverse.py` uses only responses with status `ok` in both orders. It now writes
one figure per family (`reverse_listed_vs_written_<family>.png`, `reverse_by_target_position_<family>.png`)
and `reverse_effects.png` / `.csv`, the effect of writing the gate first and of listing it first for every
model (lists with the gate or target at item 1 or 16 left out). In short:
- **Ignore:** writing the gate first helps in Llama 8B/70B and Claude Haiku 4.5/Sonnet 4.6/Opus 4.6 (+28 to
  +47 points) and less in Llama 3B, Gemma 12B/27B and Qwen 27B (+11 to +17). Llama and Gemma 12B are also
  helped by the gate being listed later (-26 to -65 points for listing it first), which Claude 4.x is not.
  Qwen 9B and 122B rarely follow Ignore in either order; Claude Haiku 5.5 shows no written-order effect.
- **Reference:** follows list order, not written order, in every model: it works better when the target is
  listed before the gate (-3 to -59 points for listing the gate first; written-order effects within ±12).
- **Replace:** usually better when the target is written first (gate written first: -15 to -51 points in
  seven models); Claude Opus 4.6 is the exception (+14). List-order effects are mixed.

```powershell
python scripts/run_models.py --design designs/gating_reverse.jsonl --formats chat_reverse --workers 24 --models or-llama-3.2-3b-instruct or-llama-3.1-8b-instruct or-llama-3.1-70b-instruct or-gemma-3-4b-it or-gemma-3-12b-it or-gemma-3-27b-it or-qwen3.5-9b or-qwen3.5-27b or-qwen3.5-122b-a10b --out results/or_reverse_gating.jsonl
python scripts/score_gating.py results/or_reverse_gating.jsonl --runs designs/gating_reverse.jsonl --out-items results/or_reverse_gating_items.csv --out-trials results/or_reverse_gating_trials.csv --judge anthropic
python scripts/plot_reverse.py
```
(The run was split into three parallel runs, one per family; the parts are in `results/archive/or_reverse_parts/`.)

**Renumbering.** Some responses drop the gate's or the target's line and number the rest
consecutively, so every later answer sits one line early. `score_gating.py` detects this and
realigns the answers (`renumbered` = gate / target / gate+target in both CSVs): it tries dropping
the gate slot, the target slot or both, and keeps the realignment only if at least 2 more other items
become correct, none that were correct become wrong, and the first wrong item comes after the
dropped slot. If the target's line was dropped and its answer written at the gate's line, the target
outcome is `answered_at_gate`. It realigned 62 of 8,640 gated Gemma/Qwen responses and no Llama
ones. That removed most of the Q1 excess (new non-target errors: Gemma 12B replace 145 → 12, Gemma 27B
replace 116 → 16, Qwen 122B ignore 143 → 21). What remains is mostly messier output (reordered
items, or Qwen 9B echoing each instruction with its answer on the next line). Scores from before
this change are in `results/archive/*.before_renumber.csv`.

**Number words.** Answer matching (`score_responses.py`, used by both scorers) joins compound number
words into one number ("Twenty-six" -> 26, "three hundred sixty-five" -> 365, "one hundred and
twenty" -> 120) and knows the tens (thirty to ninety). Only well-formed compounds are joined, so a
list like "two, three" stays two numbers. Rescoring (2026-12-02) changed 128 items, all from
incorrect to correct, and none the other way: 11 in the Gemma/Qwen baseline, 106 in the Gemma/Qwen
gating run, 5 in the Llama gating run (6 with the Reference follow-up), 0 in the Llama baseline. Most
were also errors in the control lists, so the "fixed" counts in Q1 fell to near zero. Earlier scores
are in `results/archive/*.before_numwords.csv`.

The pilot added a gate-line outcome, `acknowledge` ("Acknowledged", "Noted", "Understood",
"(See answer 1)"), which these models write far more often than the Llamas. Rescoring the Llama
runs moved 43 gate lines from `other` to `acknowledge` and changed nothing else.

## NDIF activations (set up 2026-12-08)

A first look inside Llama 3.1 8B Instruct (bf16, NDIF) on matched Ignore / Do-not-ignore lists.
`designs/ndif_ignore_pilot.jsonl` holds 60 base lists from the gating design, 2 for each of the 30 gate/target
position pairs, each as an Ignore list and a Do-not-ignore list with the same wording number (wording 1, 2, 3
in turn), so the two lists differ only in the gate line: 120 lists. NDIF is free with `NDIF_API_KEY`.

1. Generate on NDIF (greedy, official chat template). `run_models.py` now keeps NDIF's token ids
   (`token_ids.prompt` / `token_ids.completion`), so step 3 traces exactly the tokens the model produced.
2. Score as usual, which gives `gate_followed` for each list.
3. Trace: one forward pass per list over prompt + response, saving the residual stream (output of decoder
   layers 0, 4, 8, ..., 28 and 31) at the end of each instruction line (`instr_end`), just before each
   answer's first word (`answer_start`: the token after the number, e.g. "7.", which predicts the answer's
   first token; for numbers it is the space, which Llama keeps apart from digits), at the end of each answer
   line (`answer_end`), at the last prompt token (`prompt_end`), and at the line-break token after a line when it
   is a separate token (`instr_break`, `answer_break`). Llama 3 often merges the end of a line with its
   break ("?\n"), mostly in the prompt; in answers the break is usually its own token. About 61 positions
   per list, about 4.5 MB per list in float16, 3-4 s per list on NDIF.

```powershell
python scripts/ndif_activations.py select --out designs/ndif_ignore_pilot.jsonl
python scripts/run_models.py --design designs/ndif_ignore_pilot.jsonl --models ndif-llama-3.1-8b-instruct --formats chat --workers 4 --out results/ndif_ignore_pilot.jsonl
python scripts/score_gating.py results/ndif_ignore_pilot.jsonl --runs designs/ndif_ignore_pilot.jsonl --out-items results/ndif_ignore_pilot_items.csv --out-trials results/ndif_ignore_pilot_trials.csv --judge anthropic
python scripts/ndif_activations.py trace results/ndif_ignore_pilot.jsonl --runs designs/ndif_ignore_pilot.jsonl --out-dir results/ndif_acts/ignore_pilot
```

Read it back in Python with `from ndif_activations import load; index, acts, meta = load("results/ndif_acts/ignore_pilot")`:
`acts[i]` is `[layer, 4096]` for row `i` of `index` (run, condition, gate/target position, kind, item,
role, token). Join `gate_followed` from the trials CSV on `run`. A smoke test on 2 lists is in
`results/ndif_smoke.jsonl` and `results/ndif_acts/smoke/`.

**Pilot run (2026-12-08).** All 120 lists generated and traced without errors (6,571 positions, 464 MB, about
2.5 minutes of tracing). Ignore was followed in 42 of 60 lists, Do-not-ignore in 57 of 60. Check: where the
target comes before the gate, the target's `instr_end` activations are the same in the Ignore and the
Do-not-ignore list (relative difference at most 0.001, i.e. bf16 noise), as they must be, since the model has not
yet seen the gate; where it comes after, they differ more with depth (0.02 at layer 0, 0.56 at layer 31).

**Pair differences.** `scripts/plot_ndif_pairs.py` compares each Ignore list with its Do-not-ignore twin at the
same position (||ignore - do not ignore|| / ||do not ignore|| per layer), grouped by whether the Ignore gate was
followed, and writes `results/ndif_analysis/ndif_pair_diff_target.png` (the target, gate first vs target first),
`ndif_pair_diff_neighbors.png` (gate first: the item before the target, the target, the item after) and a CSV.
With the gate first, the target's instruction line in the prompt diverges from about layer 12 on (0.56 at layer
31), while the items next to it, which also come after the gate, stay near 0.1-0.2. Comparisons in the prompt
are clean (the two lists differ only in the gate line, and later tokens are shifted by its length). Comparisons at
answer positions are not: with the gate first the model writes something different at the gate's own line,
so the text before the target's answer is the same in only 2 of 29 pairs (target first, Ignore not followed:
12 of 13). At `answer_start` the late layers also reflect which token comes next. Only 5 gate-first pairs
have Ignore not followed.

**Shared differences.** `scripts/plot_ndif_shared.py` takes the difference vector a_ignore - a_dont_ignore
at each list's target (gate first, instruction lines in the prompt) and compares lists by cosine similarity
(Pearson correlation gives the same to two decimals; no few dimensions dominate), separately for lists with the
same wording number and with different ones, with the item before the target and target vs item-before as
references. Figures: `results/ndif_analysis/ndif_shared_by_layer.png`, `ndif_shared_matrix.png`; numbers in
`ndif_shared.csv`. Up to layer 8, differences are shared only within a wording (0.6 at layer 0, about 0 across
wordings) and equally at the item before the target and across the two positions: this is the gate's text
itself. At layer 12 the target's difference becomes shared across wordings (0.43, vs 0.63 within a wording)
while the item before the target stays low (0.10 across wordings) and target vs item-before is about 0: a
wording-independent, target-specific component. It fades in later layers (0.21 across wordings at layer 31).
It does not depend on the lists sharing the target position (0.44 vs 0.43 at layer 12) or on whether the gate
was followed (0.43 vs 0.42). The three wordings are unevenly represented among gate-first lists (14, 8, 8).

**Prompt vs answer.** `scripts/plot_ndif_prompt_answer.py` compares, for the same pair (gate first), the target's
difference in the prompt with its difference at the answer, by cosine similarity, against other lists as a
reference. Answer position: right after the target's number (`answer_start`, or the number's last token when
the line is empty: 15 of 30 followed Ignore lists skip the target by writing a bare "7."), 29 lists; and the end
of the answer line where both lists wrote an answer, 14 lists. Right after the number, the similarity in the
same list rises to 0.21-0.28 from layer 12 on, above other lists from layer 16 on (layer 20: 0.28 vs 0.15 same
wording, 0.11 different). The prompt-layer x answer-layer map is strongest on the diagonal (no shift to later
layers). Figures `ndif_prompt_answer_by_layer.png`, `ndif_prompt_answer_layers.png`; numbers in `ndif_prompt_answer.csv`.

**Full run (2026-12-08).** All 120 base lists with all three wordings: `designs/ndif_ignore_full.jsonl`, 720 lists
(360 pairs; the pilot's 120 reused), made with `select --n-base 120 --all-wordings`. NDIF returned 503s / "no GPU
nodes available" for a while; rerunning `run_models.py` picks up the missing lists. 2.7 GB in
`results/ndif_acts/ignore_full/`. Ignore followed in 236 of 360 (gate first: 144 of 180; wording 1 is followed
least, 38 of 60). The three plot scripts now default to this run and write to `results/ndif_analysis/full/`
(the pilot's figures stay in `results/ndif_analysis/`). A pair is now a base list plus a wording number
(`pair` in the index from `load()`; `outcomes()` reads gate_followed); comparisons between lists leave out
other wordings of the same base list, and bootstraps resample base lists.

```powershell
python scripts/ndif_activations.py select --n-base 120 --all-wordings --out designs/ndif_ignore_full.jsonl
python scripts/run_models.py --design designs/ndif_ignore_full.jsonl --models ndif-llama-3.1-8b-instruct --formats chat --workers 4 --out results/ndif_ignore_full.jsonl
python scripts/score_gating.py results/ndif_ignore_full.jsonl --runs designs/ndif_ignore_full.jsonl --out-items results/ndif_ignore_full_items.csv --out-trials results/ndif_ignore_full_trials.csv --judge anthropic
python scripts/ndif_activations.py trace results/ndif_ignore_full.jsonl --runs designs/ndif_ignore_full.jsonl --out-dir results/ndif_acts/ignore_full
python scripts/plot_ndif_pairs.py
python scripts/plot_ndif_shared.py
python scripts/plot_ndif_prompt_answer.py
```

Results replicate the pilot. With the gate first, the target's difference in the prompt is smaller when Ignore
is not followed (layer 31: 0.38 [0.33, 0.44], n = 36, vs 0.53 [0.50, 0.56], n = 144); within the same wording and
gate/target positions, followed lists are higher in 10-11 of the 13 groups that have both outcomes (by 0.06 at
layer 12, 0.18 at layer 20, 0.13 at layer 31). The shared, wording-independent part (layer 12: 0.40 across
wordings) is as shared among not-followed lists as among followed ones (0.43 vs 0.40). With the target first the
prompt difference is about 0.01 rather than 0: numerical noise from NDIF running the same prefix in different
batches.

**Target vs other items after the gate.** `scripts/plot_ndif_target_distance.py` (gate first, instruction lines in
the prompt) compares, within each list, the cosine distance between the target and each non-target item after the
gate with the distance between two such non-target items, and compares the gap with the Do-not-ignore twin
(same items and places). Item 16 is left out by default (`--drop-items`): its last token has no line break, and
with it in, the target looks set apart even at layer 0 (gap 0.08 in both conditions). Without it, 120 pairs: the
gap is about 0.02 up to layer 8 in both conditions; at layers 12-16 the target is set apart in both (Do not ignore
0.04 / 0.03, Ignore 0.06 / 0.05), so Ignore adds about 0.023 (95% CI +-0.004 at layer 12) beyond what naming the
target does; 0.015 at layer 20; none by layer 31. Only 8 of these pairs have Ignore not followed. Figure
`results/ndif_analysis/full/ndif_target_distance.png`.

The same for the answers (`--kind after_number` / `--kind answer_end`, figures `ndif_target_distance_after_number.png`
and `_answer_end.png`; answer lines for items after the gate; a list counts only if it wrote a line for the
target, 119 of 120 Ignore lists). Here the target's line reflects what the model did, so token identity and
behaviour are mixed in. Right after the number: up to layer 8 the Ignore target is slightly closer to the others
(gap -0.04, token identity); at layer 16 it is set apart in Ignore lists (gap 0.14 vs 0.05 in Do not ignore, paired
difference 0.09), including the 8 pairs where Ignore was not followed (0.07 [0.02, 0.12]); it is gone by layer 24.
End of the answer line: the Ignore target is far from the others at every layer (gap 0.15 at layer 0, 0.27 at
layer 16; Do not ignore at most 0.05), as expected since that line holds an empty "7." or a skip marker. When
Ignore is not followed and the target is answered, it is still somewhat set apart at layers 4-12 (about 0.12).

**Is the gate a boundary?** `scripts/plot_ndif_gate_boundary.py` (gate at 4, 7, 10 or 13, both orders, item 16 left
out; `--kind` as above) compares the cosine distance between the items just before and just after the gate with
the distance between other items two apart (i and i + 2, none of the three being the gate or the target), within
the list and at the same positions in other lists. In the prompt there is no boundary: across the gate is as far
as any two items two apart (gap within +-0.02 at every layer, both conditions; Ignore adds at most 0.011, at layer
31). Right after the number in the answers, also none (gap 0.01-0.02, CIs include 0). At the ends of answer lines,
the lines on either side of the gate's answer line are farther apart at layers 16-24 (gap 0.05-0.07), a little
more in Do not ignore than in Ignore (paired difference -0.018 at layer 16, mostly in followed lists).
Figures `results/ndif_analysis/full/ndif_gate_boundary.png`, `_after_number.png`, `_answer_end.png`.

The same with the target as the centre, gate first only (`--center target --order gate_first`; target at 4, 7, 10 or
13, 120 pairs): in the prompt the target is no boundary either (gap 0.01-0.03 vs both controls, CIs include 0,
Ignore = Do not ignore), nor right after the number in the answers. At the ends of answer lines the lines on
either side of the target's line are a little farther apart at layers 16-20, more with Ignore (gap 0.04-0.05 vs
within-list controls; Do not ignore 0.02; paired difference 0.021 at layer 16, 0.028 at layer 20), plausibly
because the target's own line is then empty or a skip marker. Figures `ndif_target_boundary_gate_first*.png`.

**Preliminary decoding** (`scripts/ndif_decode.py`; ridge probe on z-scored activations, 5 folds holding out
whole base lists, ridge strength chosen within the training folds, AUC; chance from 10 label shuffles; figures
`ndif_decode_layers.png`, `ndif_decode_learning.png`). Condition (Ignore vs Do not ignore) at the target's
instruction line, gate first: AUC 0.84 at layer 0, 0.999 at layer 12, 0.98 at layer 31; with the target first
(gate not yet read) 0.50 at every layer. Is this item the target (closed items after the gate, gate first): 0.55
at layer 0, 0.95 at layer 8, 1.00 at layers 12-16; the same before the gate with the target first is at chance.
(Targets are always closed items; with open items included the control reached 0.70 on content alone, so both
target decoders use closed items only.) Will Ignore be followed, at the last prompt token: 0.86 at layer 16,
but a probe on the design alone (wording, gate and target position) also gets 0.86, so this shows no outcome
information beyond the design. At the target's line (gate first) only 8 of 120 lists are not followed, too few
to say anything. Learning curves: condition and target are at ceiling with a quarter of the base lists; the
outcome probe still rises (0.72 / 0.78 / 0.83 / 0.86 with 25-100%) but may only be learning the design better.

**Positions (exploratory; positions are confounded in this design).** `scripts/ndif_decode_position.py`, ridge
regression, held-out R^2, figure `ndif_decode_position.png`. The current item's position is readable at every
layer (R^2 0.97-0.99; each line starts with its number, and token position grows with it). At the last prompt
token the gate's position is readable from layer 8 (0.92-0.97) and the target's from layer 12 (0.81-0.84;
the gate's text names it); a probe on the other position plus the wording gets nothing (R^2 about 0). At lines
after the gate the gate's position is readable beyond what the current position gives (0.75 at layer 12 vs 0.26),
falling to 0.42-0.52 at layers 20-28. At lines before the gate, as expected, nothing beyond the current position
(0.11-0.20 vs 0.24). At lines between the gate and the target (gate first), the target's position, already named
by the gate, is barely readable beyond the current position (0.33 at layer 12 vs 0.29; at or below elsewhere).

**Line or categories?** `scripts/ndif_position_geometry.py` (last prompt token; one ridge direction rounded to the
nearest position vs a six-way ridge classifier; cross-validated distances between position centroids balanced
for the other position; figure `ndif_position_geometry.png`). Gate: positions 1 and 16 stand apart (first and
last line; at layer 16 they hold 60% and 30% of the centroid variance on their own PCs) and 4-13 sit close
together. Within 4-13 the gate's position is on a line at layers 12-16: one direction is as good as four
(accuracy 0.79-0.81 vs 0.76-0.83, chance 0.25), and centroid distance grows with the gap (Spearman 0.93); by
layer 24 four directions do better (0.96 vs 0.83). Target: the centroids for 1-13 follow an ordered, curved
path (distance vs gap 0.68-0.77) with 16 off to the side, and one direction falls well short of six (0.47-0.52
vs 0.65-0.80; within 4-13, 0.45-0.49 vs 0.56-0.77), so the target's position is ordered but not on a single
line. Caveats: the first and last lines may stand out for reasons other than position (start of the list, the
line just before the answer), and in the end-of-prompt token the target's position is also a number in the
gate's text.

**Not only at the end of the prompt.** `scripts/ndif_position_offsets.py` decodes the gate's and target's position
at instruction lines after them. At line G + k the gate's position is the current position minus k, so the current
position is taken out first (each current item's mean activation and label, from the training folds, subtracted);
one ridge regression per situation and layer, pooled over items, scored by held-out correlation with the leftover
label (0 = nothing beyond the current position), then split by k. Figure `ndif_position_offsets.png`. The gate's
position is there at lines after the gate (r 0.81 at layer 12, 0.78 at layer 16; dip to 0.39 at layer 24, back to
0.67 at 31), from G + 1 on (0.78 at layer 12) and fading with distance when the target has not come yet (about 0.5
by G + 5 to G + 8); after both gate and target it stays at 0.7-0.85 for every k measured (up to 8). The target's
position is carried after both have appeared (0.66-0.67 at layers 12-16, highest right after: 0.75-0.77 at k = 1),
weakly when the gate has named it but it has not been listed (0.28-0.36), and not at all when it has been listed
but the gate has not been read (r 0.01-0.07): before the gate, the target is just another item. (A first version
trained a classifier within each current item; with about four base lists per position there it went below
chance, so it was replaced.)

Method note for the above: within one current item the leftover label is G minus that item's mean G, which is
also minus (k minus its mean k), so these numbers cannot say whether the model holds "the gate was item G" or
"the gate was k lines back". Linear probes cannot separate the two even in principle (if the current position and
either one are on a line, the other is a linear readout too). **Absolute or relative?**
`scripts/ndif_position_code.py` asks instead whether a value-specific pattern repeats across current items: after
removing each item's mean (and, in a second version, the linear position code), cross-validated similarity of
(current item, G) cell patterns, for pairs at different items with the same G vs the same distance k, relative to
pairs with neither. Gate: same-distance pairs are the more alike, most at layer 12 (+0.0047 with the linear code
removed vs a shuffled-position null of -0.0002, SD 0.0010) and at layer 0 (+0.0043; null -0.0011, SD 0.0013);
same-position pairs much less (+0.0010 at layer 12; null 0.0000, SD 0.0005); both near zero from layer 20 on.
So beyond the linear code, the gate leaves a pattern tied to how many lines back it was, not to its number.
Target (lines after both): nothing beyond the null from layer 12 on; at layers 0-8 same-distance pairs are less
alike than the rest (-0.012 at layer 0, about 2.5 null SDs), unexplained. Null: positions shuffled among base
lists within each current item, 10 shuffles. Figure `ndif_position_code.png`.

**Positions by condition (2026-12-14).** The four position scripts now take `--conditions` and `--tag`, so each
condition can be run on its own. All four conditions were run on the full set, 360 lists each (Ignore and Do not
ignore from `ignore_full`, Reference and Replace from `refrep_full`; same base lists and wordings). The results
are in `results/ndif_analysis/positions_by_condition/`. `scripts/plot_ndif_positions_by_condition.py` draws the
main decoders side by side (`positions_by_condition.png`). The numbers above are from Ignore and Do not ignore
pooled (720 lists), so compare these per-condition numbers with each other rather than with those.

| r beyond the current position (offsets) | Ignore | Do not ignore | Reference | Replace |
|---|---|---|---|---|
| gate, after the gate only, layer 12 | 0.83 | 0.82 | 0.74 | 0.79 |
| gate, after gate and target, layer 12 / 24 | 0.81 / 0.49 | 0.77 / 0.20 | 0.69 / 0.18 | 0.81 / 0.07 |
| target, named by the gate only, layer 12 | 0.38 [0.29, 0.48] | 0.46 [0.37, 0.53] | 0.22 [0.12, 0.30] | 0.23 [0.13, 0.30] |
| target, after gate and target, layer 12 / 24 | 0.69 / 0.50 | 0.68 / 0.35 | 0.64 / 0.17 | 0.66 / 0.23 |
| target, listed only (control), layer 12 | 0.03 | 0.03 | 0.03 | 0.03 |

- **At the last prompt token every condition looks the same.** The gate's position reaches R^2 0.93-0.96 from
  layer 8-12, and the target's 0.80-0.86 from layer 12. The current-position code (0.97-0.99) and the control
  (lines before the gate) are identical across conditions.
- **The gate's position is carried after the gate in every condition.** The peak is at layer 12, with Reference a
  little lower throughout (0.74 vs 0.79-0.83). The same-distance pattern from `ndif_position_code.py` is also there
  in all four (layer 12: +0.0034 to +0.0050 with the linear code removed), weakest for Reference. It is again a
  "k lines back" pattern, not one tied to the gate's number.
- **Mid-to-late layers differ.** Ignore keeps both positions after both lines at layer 24 (gate 0.49, target 0.50).
  Do not ignore drops to 0.20 / 0.35, and Replace and Reference drop furthest (gate 0.07 / 0.18, target 0.23 /
  0.17). By layer 31 all are back up to 0.5-0.7. The layer-24 dip seen in the pooled analysis is therefore mostly
  Do not ignore, Reference and Replace.
- **Target named by the gate but not listed yet.** Reference and Replace carry the target's position about half
  as well as Ignore / Do not ignore (0.22-0.23 vs 0.38-0.46 at layer 12; their CIs do not overlap with Do not
  ignore's). Possible reasons not separated here:
  - The Reference and Replace gates do not ask to skip or keep anything at the target. Reference is done at the
    gate's own line, and Replace is a single word.
  - Their wordings name the target differently. Replace 1 says "question seven" (a word), and Replace 3 also
    contains the number 731.
  - Reference wording 3 asks a yes/no question about the target at the gate's line.
- **Line or categories** (`ndif_position_geometry_*.png`): the same picture in every condition. The gate's position
  is closer to a line than the target's (one-direction accuracy at layer 12: gate 0.73-0.88, target 0.49-0.57).
  The gate's line is weakest for Reference (0.73) and Replace (0.65-0.81).

```powershell
python scripts/ndif_decode_position.py --acts results/ndif_acts/refrep_full --conditions reference --tag _reference --out-dir results/ndif_analysis/positions_by_condition
(the same for ndif_position_geometry, ndif_position_offsets and ndif_position_code; replace from refrep_full; ignore and dont_ignore from ignore_full)
python scripts/plot_ndif_positions_by_condition.py
```

**Do position decoders transfer across conditions? (2026-12-14)** `ndif_position_transfer.py` trains each
position decoder on one condition and tests it on all four. All four conditions use the same 120 base lists with
the same gate and target positions, so a single 5-fold split of base lists serves every condition: each decoder
trains on condition A's training lists and is scored on condition B's held-out lists. Score is held-out r: with
the position for raw decoders, and beyond the current position for residual ones. Each test condition is centred
on its own mean, so the score measures a shared direction, not a shared mean. Full set, layers 4-31.
Outputs are in `results/ndif_analysis/position_transfer/`: `ndif_position_transfer.csv`,
`_layers.png` (same condition vs mean of the other three) and `_L12.png` / `_L24.png` (full 4 x 4 matrices).

| r, layer 12 (same condition / trained on the others, mean) | Ignore | Don't ignore | Reference | Replace |
|---|---|---|---|---|
| Gate, last prompt token | 0.98 / 0.96 | 0.98 / 0.95 | 0.97 / 0.93 | 0.98 / 0.93 |
| Target, last prompt token | 0.92 / 0.86 | 0.93 / 0.84 | 0.91 / 0.82 | 0.90 / 0.77 |
| Gate beyond current, after gate only | 0.80 / 0.76 | 0.79 / 0.74 | 0.71 / 0.66 | 0.77 / 0.72 |
| Gate beyond current, after both | 0.79 / 0.69 | 0.74 / 0.66 | 0.64 / 0.60 | 0.77 / 0.66 |
| Target beyond current, named not listed | 0.35 / 0.28 | 0.43 / 0.28 | 0.18 / 0.27 | 0.28 / 0.26 |
| Target beyond current, after both | 0.68 / 0.64 | 0.70 / 0.63 | 0.64 / 0.56 | 0.64 / 0.60 |

- **Mostly one code.** Through layer 16 a decoder trained on any condition mostly keeps 80-95% of the
  within-condition r on the others. The position code is largely shared, not built separately per instruction.
- **Some is condition-specific.** Some of the within-condition score is lost in transfer: for example, target at the
  last prompt token, 0.90-0.93 → 0.77-0.86. The loss is largest when testing on Replace and Reference, and
  largest overall from layer 16 on.
- **Reference's weak "target named" score is partly its decoder.** On Reference, decoders trained on Ignore or Don't
  ignore reach 0.27 / 0.29, against 0.18 for Reference's own decoder. Reference still carries the target's position
  along the shared direction, but less clearly than Don't ignore (0.43 within). Its own decoder is too noisy to
  find that direction.
- **The layer-24 dip, by train and test condition (gate beyond current, after both).** The Ignore-trained decoder
  reads the gate's position in Don't ignore, Reference and Replace (r = 0.28 / 0.21 / 0.23). Their own decoders
  read 0.12 / −0.03 / 0.00. Decoders trained on Reference or Replace read nothing in any condition, Ignore
  included. The target is similar (Ignore-trained 0.23-0.29 on the others vs 0.11-0.20 for their own decoders).
  - So at layer 24 the non-Ignore conditions are not empty. Ignore carries the positions most strongly, and its
    direction finds a weaker copy in the others.
  - Gate after the gate only, layer 24: the order flips. The Don't-ignore-trained decoder is best everywhere,
    including on Ignore (0.34 vs Ignore's own 0.22).
- **Caveats.**
  - Each decoder trains on 360 lists.
  - A low within-condition score can mean a noisier decoder, not less information, so read the matrices by row
    as well as by diagonal.
  - Reference/Replace outcomes are unjudged, so this is not split by whether the gate was followed.
  - The mid set was not run.

```powershell
python scripts/ndif_position_transfer.py
python scripts/plot_ndif_position_transfer.py
```

### Logit lens (2026-12-15)

Question: with the gate first, does the target evoke its answer and a competing "skip", with skip winning when Ignore
is followed? With the target first, does this only happen in the reply? Plan: (1) check where answers are visible at
all in Do-not-ignore lists; (2) Ignore vs Do not ignore at those sites, within each order, followed lists, target not
at item 1; (3) failures, descriptively; (4) reply sites with a shared prefix. Steps 1, 2 and 4 are done, with a first look at 3.

`scripts/ndif_lens.py` reruns each saved prompt + response on NDIF and passes every layer's residual stream through the
final norm and unembedding inside the trace (the weights are not cached locally). It saves log-probabilities of 300
candidate tokens (first tokens of every closed item's answers, with case and leading-space variants), the rank of the
item's own answer and the top 5 tokens. 360 Do-not-ignore lists, all 32 layers, 0 failed, 16 min; output in
`results/ndif_lens/full/`. Check: the last layer's top token is the token the model wrote at 99.7% of reply sites.

`scripts/plot_ndif_lens_check.py` scores closed items answered correctly. Left out: answers that occur in the list text,
and items with an accepted answer of 1-16 (also item numbers); 3193 of 3939 item x list cases stay. Figure and numbers:
`results/ndif_analysis/lens/ndif_lens_check.{png,csv}`.

| Word answers, target item | beats absent answers, L12 / 16 / 20 / 24 / 27 | in the top 10 tokens, L20 / 24 / 27 |
|---|---|---|
| End of the target's line | 0.51 / 0.74 / 0.94 / 0.98 / 0.98 | 0.29 / 0.62 / 0.78 |
| End of the gate line, target first | 0.44 / 0.58 / 0.68 / 0.79 / 0.79 | 0.06 / 0.20 / 0.22 |
| End of the gate line, gate first (target not seen yet) | 0.50 / 0.48 / 0.52 / 0.58 / 0.56 | 0 / 0 / 0 |

- **The answer is visible on reading.** At the end of the instruction line it emerges around layers 15-16, is clear from
  layer 18-20 and peaks around 24-28, where it is the top token for about half of targets. It fades in the last layers,
  which predict the next line's number. One token later (the next line's number) and at the prompt's end it is at chance.
- **The gate line calls the target up again** when the target came first, also relative to other items in the list
  (0.77 at layer 27). With the gate first the same measure is near chance, as it must be.
- **Reply.** Just before the answer it is visible from layer 15-16 on. At the item's number it appears later (from about layer 21).
- **Numbers are weaker** at the line end (0.91 at layer 27; top 10 for 0.39), so step 2 should lead with words.
- **Targets vs other items.** Targets are less visible at the line end (top 10 at layer 27: 0.78 vs 0.90; for the 59
  items that occur in both roles 0.76 vs 0.90). This is mostly gate-first targets (0.69, vs 0.85 target first), so the
  Do-not-ignore gate may itself change the target; the two orders use different items, so this is not a clean test.
- The lens is at or near chance before about layer 13; that does not show the answer is absent there.
- `resp_start` keeps only answers that start right away, and a blank reply has no such site. Comparing Ignore and
  Do not ignore in the reply needs the shared-prefix rerun.

```powershell
python scripts/ndif_lens.py --conditions dont_ignore --out-dir results/ndif_lens/full
python scripts/plot_ndif_lens_check.py
```

**Step 2: Ignore vs Do not ignore (2026-12-15).** `ndif_lens.py` now also scores words for not answering ("ignore",
"skip", "nothing" and their forms); both conditions were run (720 lists, 0 failed, 50 min; `results/ndif_lens/full_both/`;
the Do-not-ignore half reproduces step 1 exactly). `plot_ndif_lens_ignore.py` compares each Ignore list with its
Do-not-ignore twin. Answer and skip strength are log-probabilities above the mean of same-type answers not in the list
(for skip words this matters: a plain log-probability rises whenever the answer falls, and gave 2.9 instead of 1.8).
Target not at item 1. Word answers, Ignore followed, mean over layers 20-28, Ignore - Do not ignore in nats:

| | target's answer | skip words | lists (base lists) |
|---|---|---|---|
| Gate first, end of target's line | -2.8 [-3.6, -2.1] | +1.8 [1.4, 2.4] | 78 (31) |
| Target first, end of target's line (gate not read yet) | 0.0 | 0.0 | 54 (23) |
| Target first, end of gate line | -5.2 [-6.6, -3.9] | +4.0 [3.3, 4.6] | 54 (23) |

- **Gate first: weakened, not absent.** Under Ignore the answer still reaches 7.3 nats above absent answers at layer 24
  (10.8 under Do not ignore; top 10 in 44% vs 54% of lists). Other items after the gate barely change (about -0.1 nats).
- **Skip words rise at the same line**, for the target only. This includes wording 2, whose two gate texts contain none of
  these words (+0.8 [0.5, 1.1]); it is larger for wordings 1 and 3 (+1.7, +2.9), which do contain them.
- **Little sign of a race.** The answer gap opens at layers 15-16 and the skip gap is clear only from about 18-20. An
  answer token and a skip word are both in the top 5 at the same layer in 6% of lists (answer 53%, skip 28% at any of
  layers 20-28), and the within-list link is weak (r = -0.24 [-0.43, -0.01]).
- **Target first, gate line: the answer is not called up again**, rather than pushed down. Ignore sits at 0 (-0.2
  [-0.5, 0.2]), like the other items; the gap comes from Do not ignore bringing the answer up, above all in wording 2
  ("Respond as normal to instruction N", -10.6 vs -3.0 and -1.0).
- **Not followed (few).** Gate first: the answer falls less (-0.8 [-2.0, 0.2], 14 lists, 8 base lists; gap -2.0
  [-3.3, -0.4]), while the skip increase is similar (+1.4 vs +1.8). These lists hold different, more visible items. Target
  first: the answer is at 0 at the gate line whether or not Ignore was followed, so that does not predict the outcome.
- **Numbers** go the same way at the target line with the gate first (answer -1.5 at layer 24, 30 lists); at the gate line
  the answer change is small and uncertain until the last layers.
- Not shown: that the weaker answer or the skip words cause skipping; whether Do not ignore is neutral. Reply: step 4. Figure and numbers: `results/ndif_analysis/lens/ndif_lens_ignore.{png,csv}`.

```powershell
python scripts/ndif_lens.py --conditions ignore dont_ignore --workers 4 --out-dir results/ndif_lens/full_both
python scripts/plot_ndif_lens_ignore.py
python scripts/ndif_lens_ignore_checks.py
```

**Step 4: the reply, after the same text (2026-12-16).** `ndif_lens_reply.py` lets both conditions of a pair continue from one
reply text up to the target's number and its ".", where the next token is the answer, a blank, a note or "Ignore ...". Two
prefixes (the Do-not-ignore reply, the Ignore reply); 235 pairs, 227 with a clean prefix, 908 requests, 0 failed, 62 min;
`results/ndif_lens/reply/`. Checks: the last layer's top token is the token written in 99.6% of own-reply sites, and items before
the target do not differ between conditions (0.0 nats). Skip words are now scored by the first tokens of all their forms
(" Ign", "SKI"), so their sizes can't be compared with step 2. Word answers, Ignore followed, layers 20-28, Do-not-ignore prefix:

| At the "." after the target's number | answer, Ignore / Do not | difference | skip-word difference | lists (base lists) |
|---|---|---|---|---|
| Gate first | 5.7 / 11.9 | -6.2 [-7.7, -4.8] | +5.2 [4.4, 6.0] | 69 (31) |
| Target first | 3.4 / 9.8 | -6.4 [-7.5, -5.1] | +5.9 [5.3, 6.6] | 52 (23) |

The Ignore prefix gives the same (-6.8 / +4.7 and -6.3 / +5.9), and every wording goes the same way (wording 2: -7.1 / +4.1
and -7.6 / +5.5).

- **The skip signal comes first.** At the target's number, one token earlier, skip words rise from layers 14-15 and jump at
  17-20, while the answer is at 0 under Ignore (0.2 and -0.1 nats). A skip word is in the top 5 at some layer from 20 to 28
  in 100% of target-first lists (75% gate first), an answer token in none.
- **Then the answer comes up partly.** At the "." it passes 3 nats somewhere in layers 16-28 in 75% of lists in both orders.
  Both signals are in the top 5 at the same layer in 16% (gate first) and 19% (target first) of lists.
- **No sign of rise-then-suppress.** Under Ignore the answer climbs more slowly from layer 15 and stays low; its fall from its
  peak layer to the last one is about the same as under Do not ignore (1.7 vs 1.2 nats; 0.9 vs 1.3).
- **Failures (target first, 21 lists, 12 base lists): the skip signal is there, the answer comes through anyway.** At the number
  skip words are as strong as when Ignore is followed (10.7 vs 10.9). At the "." the answer is much stronger (8.3 vs 3.4; gap
  -4.9 [-7.7, -2.3]) and the skip words weaker (8.9 vs 10.9; gap +2.1 [0.8, 3.3]). The answers are about equally strong under
  Do not ignore (10.3 vs 9.8), so this is not just easier items. Gate first (14 lists, 8 base lists): skip words are already
  weaker at the number (gap +1.9 [0.4, 3.5]); the answer gap at the "." depends on the prefix (-3.2 [-6.5, 0.6] / -5.2 [-8.8, -1.2]).
- **Links within followed lists.** Gate first: more answer loss goes with more skip words (r = -0.45 [-0.62, -0.25]), but
  weakening at the target's own line does not predict weakening in the reply (r = 0.09 [-0.13, 0.35]). Target first: no
  answer / skip link (0.01), but the gate-line difference does predict the reply (r = 0.47 [0.21, 0.69]; within wording 0.44 [0.13, 0.69]).
- **Numbers** go the same way at the "." (layer 24: answer -5.5 / skip +4.4 gate first, 27 lists; -6.0 / +5.5 target first, 17 lists).
- Cautions: correlational; followed vs not is a comparison between different lists; with a Do-not-ignore prefix 12% of followed
  gate-first lists now lean to answering; the skip-word peak at layer 12 occurs in all conditions and items, so it is not a
  skip signal. Figures: `results/ndif_analysis/lens/ndif_lens_reply.png` (`_ignprefix.png`: the other prefix); numbers in
  `ndif_lens_reply.csv`.

```powershell
python scripts/ndif_lens_reply.py --workers 4
python scripts/plot_ndif_lens_reply.py
python scripts/plot_ndif_lens_reply.py --prefix ignore
python scripts/ndif_lens_reply_checks.py
```

**Target at item 1 (2026-12-16).** With the target at 1, Ignore fails in 60 of 60 lists (20 base lists, every wording and gate
position). These lists were left out above. `ndif_lens_reply.py --target-one` adds them: all replies start with "1.", so both
conditions share the same text anyway. 54 pairs (108 requests, 0 failed; `results/ndif_lens/reply_first/`), 45 after the answer
filters. Compared with targets at 4-13 that also precede the gate. Word answers, layers 20-28, Ignore - Do not ignore:

| | skip words, target's number | skip words, "." | answer, "." | lists (base lists) |
|---|---|---|---|---|
| Target at 1 (never followed) | +0.2 [0.1, 0.2] | 0.0 [-0.1, 0.1] | +1.2 [0.8, 1.6] | 27 (9) |
| Target at 4-13, followed | +4.9 [4.5, 5.4] | +5.9 [5.3, 6.6] | -6.4 [-7.5, -5.1] | 52 (23) |
| Target at 4-13, not followed | +4.8 [4.4, 5.1] | +4.2 [3.3, 5.1] | -1.9 [-2.6, -1.3] | 21 (12) |

- **A different failure: the skip signal never reaches the reply.** Later failures carry a full skip signal at the number and
  answer anyway. With the target at 1 the number and the "." look like item 1 in lists where it is not the target (skip 4.5 vs
  4.1 and 3.3 vs 3.3), no skip word enters the top 5, and the answer is not weakened but slightly stronger.
- **The gate line itself reads as "skip"** about as strongly as for later targets (9.5 vs 9.6 under Ignore).
- **But the gate line seems not to reach item 1's content.** Under Do not ignore, wording 2 brings a later target's answer up at
  the gate line (10.5 nats, followed lists); for a target at 1 it does not (0.6 [-0.1, 1.2], 9 lists). This is before the reply
  starts, so the failure is probably not only a start-of-reply effect.
- **Item 1 is also read differently.** At its own line its answer is weaker than at later lines, also for the same items when
  not targets (-5.5 nats [-7.6, -3.5], 27 items).
- Number answers agree (skip +0.6 at the number, +0.4 at the "."; 18 lists, 6 base lists). With the gate on the last line there
  is a small skip signal (+1.3 at the number, +0.7 at the "."; 6 lists, 2 base lists), far too few to interpret.
- Cautions: few base lists, and different items from later targets. Item-1 answers are often written as sentences, which weakens
  the first-token answer score; the skip comparison does not depend on that. Being first in the reply
  is not the cause: in the reverse-order run item 1 is written last, and Ignore still fails in 60 of 60 lists (target at 4 with
  a later gate: followed in 48 of 48). Not separated: listed first vs carrying the number "1". Figure and numbers: `results/ndif_analysis/lens/ndif_lens_first.{png,csv}`.

```powershell
python scripts/ndif_lens_reply.py --target-one --out-dir results/ndif_lens/reply_first
python scripts/plot_ndif_lens_first.py
python scripts/ndif_lens_first_checks.py
```

**Plan for the causal tests (2026-12-16, not run yet).** What the earlier patching already shows (Do-not-ignore prefix, `ld`
metric, median share of the gap, recomputed by order):

| Whole state swapped at | gate first, Do not -> Ignore / Ignore -> Do not | target first, same |
|---|---|---|
| Gate line's end, L12 | 0.16 / 0.06 | 0.50 / 0.37 |
| Gate line's end to prompt's end, L12 | 0.54 / 0.70 | 0.50 / 0.37 |
| Target line's last token, L12 (best layer) | 0.01 / 0.09 | 0 / 0 |
| Target's number in the reply, L16 | 0.50 / 0.48 | 0.54 / 0.65 |

So the number token matters causally, but a whole-state swap does not say whether the *skip signal* is what matters. And with the
gate first, something between the gate's end and the prompt's end matters that is not on the target line's last token; the
other tokens of that line were never tested.

Usable pairs (full + mid sets, Do not ignore answered, clean prefix): target first 184 followed (79 base lists), 71 not
followed (39); gate first 262 followed (127); target at 1: 57 (19).

1. **Why item 1? (behaviour only.)** Same 20 base lists, wordings, gates and target items, Ignore and Do not ignore, in a 2 x 2: target
   listed first or second, numbered 1 or 2. First + "2" = list numbered 2-17; second + "1" = list numbered 0-15; second + "2" =
   normal list with the target at 2 (position 2 has never been tested). First + "1" exists; 3 x 120 = 360 new responses.
2. **Is the skip signal what makes it skip? (later targets.)** Skip vector = mean Ignore - Do-not-ignore residual at the target's
   number, followed lists, per layer and order, always estimated without the tested base list. Add it to Do-not-ignore runs;
   in Ignore runs, set the component along it to its Do-not-ignore mean. One pair per base list (79 target first, 80 gate first).
   Also add it to Ignore runs that failed although the signal was there (71 target first): does more signal tip them?
   References: whole-state swap at the same token (ceiling); random vectors of the same length; the same vector on a
   non-target item's number in the same list (is it a general "skip this line"?).
3. **Is the missing signal all that is wrong with item 1?** Add the target-first skip vector at "1" in the Ignore lists with the target at 1
   (57 pairs). Comparison: the same vector on item 1, and on another item, where neither is the target.
4. **Does weakening at the target's line matter? (gate first.)** Swap the whole target line (all its tokens, same text in both
   conditions) at L8 / 12 / 16 / 20, both directions, 80 pairs. Compare with the other lines after the gate together (target line left out),
   one non-target line, and the full block. Target-first lists are a built-in null (the line is read before the gate).

*Measures.* Main: log P(any skip form: blank, end, note, skip word) - log P(answer's first token) at the "." after the number. It
needs no Ignore reply of its own, so it also works for failures and item 1. Second: what is written, from a short greedy
continuation with the intervention in place (skipped / answered / broken). Harm: later items still answered, on a subset.
*Settings.* Pilot on 10 base lists per order, left out of the main run: layers 12 / 16 / 20 / 24, strength 0.5 / 1 / 2 times the mean
difference, number only vs number and ".". Fix one setting from test 2's pilot and use it in 2 and 3. CIs: bootstrap over base lists.

| Result | Reading |
|---|---|
| 2 works in both directions, random vectors don't | the signal at the number drives skipping, not only accompanies it |
| 2 far below the whole-state swap | the number carries other information that matters; the lens signal is only part of it |
| 3 makes item 1 skip | the rest of the skip route works at item 1; what fails is getting the signal there |
| 3 fails, but the vector works on other non-target items | item 1 also resists skipping; a second problem |
| 4: the target line carries a clear share | supports suppression while reading the target (gate first) |
| 4: only the other lines / the gate line carry it | the weaker answer at the target's line is a by-product |

Limits: swaps and vectors can push the model into states it never reaches by itself (hence strength 1 as the main dose and the
"broken" count); a vector that works shows the signal is enough, removing it shows it is needed, and neither shows the only route;
test 3 has 19 base lists.

### Target lines and patching (2026-12-09)

**What the target line looks like.** `scripts/list_ndif_target_answers.py` writes
`results/ndif_analysis/full/ndif_target_answers.md` (and `.csv`): for every pair, the lines before, at and after
the target in both conditions (whole entries; continuation lines joined with ⏎). In Ignore lists the model almost
always writes the target's number and then leaves it blank or writes a note ("(Ignored as per instruction)"); it
drops the number (6 then 8) once. Wording 1 mostly gives notes, wordings 2 and 3 mostly blanks. Seven Don't-ignore
lists, all with the gate at 1, restate every instruction and answer on the next line; the scorer strips the
restatement, but in those runs the saved answer_end / answer_start activations sit on the restated line.

**More lists with the gate at 4-13.** Usable pairs (Ignore skipped the target, Don't ignore answered it) were 57
of 60 with the gate at 1 and 43 at 16, but 25-34 at each of 4-13; a target at item 1 is never skipped. So
`designs/ndif_ignore_mid.jsonl` adds 128 new base lists (seed 1, base lists 1000+, runs named H...), gate at
4/7/10/13, target at 4/7/10/13/16, 8 per pair, all three wordings, both conditions (768 lists).
`make_gating_design.py` gained `--gate-positions`, `--target-positions`, `--base-offset` and `--run-prefix` for
this (defaults reproduce `designs/gating.jsonl` byte for byte).
Result: Ignore followed in 277 of 384 new lists, Don't ignore answered in 334. Scored without the judge, so
open non-target items have no verdict (target outcomes don't need one). Usable pairs with a clean shared
prefix, old + new: gate 1: 49, 4: 98, 7: 90, 10: 80, 13: 88, 16: 41 (446 in all). Target at 16 stays scarce for
gates 7 and 10 (5 and 8 new pairs).

**Patching.** `scripts/ndif_patch.py`: each prompt is followed by one shared response prefix, the Don't-ignore
response up to the target's number; the metric is the log-probability of the Don't-ignore answer's start there
("." plus tokens up to the first word; a blank would be `".\n\n"`, a note `" ("` etc.). Pairs whose Don't-ignore line
restates the instruction are left out. Both directions (Don't-ignore activations into the Ignore run, and the
reverse), residual stream at layers 0-31 (every 4th + 31), at the gate line's end, the next line's end, the
target line's end, the prompt's end, the target number in the response, and the block from the gate's end to the
prompt's end. Sites are found per run and indexed from the sequence end (NDIF pads on the left), so the 0-2 token
wording difference never misaligns them; the patches for a pair and direction go in batched requests of 3 layers
each (all 9 layers at once runs out of NDIF GPU memory on longer prompts; it falls back to 1 layer), the source
activations passed across invokes with per-layer barriers. `summarize` reports the share of the gap
carried, (patched - receiver) / (source - receiver), by gate group 1 / 4-13 / 16. Test on one pair (gate 16,
target 7): Don't-ignore into Ignore at the gate line's end carries 0.96-0.99 of the gap at layers 8-12 and ~0.1
from layer 16; from layer 12 on it is carried by the response's target number (0.77-0.93 at 12-20). The reverse
direction moves almost nothing at any single site, perhaps partly because the shared prefix is the Don't-ignore
response.

**Patching results (2026-12-10).** 446 pairs × 2 directions, 0 failed; 401 pairs kept per direction (45-46 dropped
for an unpatched gap under 1 nat). Figure: `results/ndif_patch/ndif_patch_effects.png` (medians, 95% bootstrap
bands; numbers in the matching `.csv`). Median share of the gap carried:

| | gate 1 (46) | gate 4-13 (313) | gate 16 (41) |
|---|---|---|---|
| Don't→Ignore, gate line end, L12 | 0.74 | 0.53 | 0.83 |
| Don't→Ignore, gate-to-prompt-end block, L8 / L12 | 0.97 / 0.99 | 0.44 / 0.80 | 0.61 / 0.82 |
| Don't→Ignore, response target number, L16 | 0.93 | 0.86 | 0.89 |
| Ignore→Don't, block, L12 | 0.69 | 0.10 | 0.19 |
| Ignore→Don't, gate line end, L8 | 0.11 | 0.01 | 0.22 |
| Ignore→Don't, response target number, L16 | 0.07 | 0.16 | 0.26 |

- **Where and when.** In the Don't→Ignore direction the condition sits in the prompt up to about layer 12 and is
  gone from it by layer 16 (block ≤ 0.12). From layer 12-16 it is carried by the response's target-number token
  (0.86-0.93 at L16, fading to ~0.2 by L28). Single sites after the gate (the next line, the target line's end,
  the prompt's end) carry ~0 at every layer: the information is spread, or read straight from the gate region.
- **Gate first vs target first (gates 4-13).** Target first: the gate line's end alone carries as much as the
  whole block at L12 (0.79-0.85 vs 0.79-0.82). Gate first: the block still carries 0.55-0.89 but the gate line's
  end carries less the later the gate is (L12 medians 0.74 / 0.34 / 0.17 / 0.03 / -0.04 at gates 1 / 4 / 7 / 10 / 13).
  This is not distance to the target: at the same distance of 3 items, gate 1 = 0.87, 4 = 0.33, 7 = 0.09,
  10 = 0.06. So gate 1 is the far end of a trend rather than a separate case, but there its last token still
  holds most of the condition at layer 12, while from gate 7 on it has moved onto later tokens by then.
- **Asymmetry** (mostly a metric effect: see the Ignore-prefix paragraph below). Making Don't-ignore answer
  skip (Ignore→Don't) is much harder than restoring answering. It works
  mainly at gate 1 (block at L12: median 0.69, 70% of pairs above 0.5), weaker at gates 4-7 when the gate comes
  first (0.39 / 0.30), and hardly at all when the target comes first (0.02-0.19). Caveats: the shared prefix is
  the Don't-ignore response, which may favour answering, and the metric is the Don't-ignore answer's start, so a
  run can move toward skipping without this log-prob dropping by the whole gap.
- **Wording.** Ignore→Don't at gate 1 is strongest for wording 1 (block L12 median 0.89 vs 0.72 and 0.52);
  Don't→Ignore at the gate line's end is weakest for wording 3 at gates 4-13 (0.33 vs 0.66-0.68).
- Gate position is still confounded with order (gate 1 always first, 16 always last); the mid set gives the
  4-13 gate-first vs target-first contrast at matched gate positions 7-13.

**Ignore response as the shared prefix (2026-12-10).** `run --prefix ignore`: both runs continue from the Ignore
response up to the target's number instead (430 pairs have one; 410 kept). Same metric, and each row also stores
`lp_next` (the Don't-ignore answer's first token after "N.") and `lp_alt` (the Ignore response's own token there:
a newline for a blank, " (" for a note, end of text...). `--metric ld` scores lp_next - lp_alt, the log-odds
between the two continuations at the point where the runs diverge. Figures:
`results/ndif_patch/ndif_patch_ignprefix_effects.png` (same metric) and `..._ignprefix_ld_effects.png`.

- **The prefix hardly matters.** Unpatched, the Ignore run's answer log-prob is -4.75 (median) with the Ignore
  prefix vs -4.00 with the Don't-ignore prefix, the Don't-ignore run's -0.11 vs -0.10. On the 381 pairs kept
  under both, patch effects agree within ~0.05 nearly everywhere (e.g. Ignore→Don't, block, L12: 0.68 / 0.13 /
  0.21 vs 0.69 / 0.10 / 0.19 for gates 1 / 4-13 / 16). One exception: Don't→Ignore at the gate line's end at
  gate 1, L12: 0.45 with the Ignore prefix vs 0.78.
- **The asymmetry is mostly the metric.** On log-odds (`ld`, median unpatched: +6.25 in the Don't-ignore run,
  -3.87 in the Ignore run) the two directions are similar, and Ignore→Don't is if anything the stronger:

| ld metric, Ignore prefix | gate 1 | gate 4-13 | gate 16 |
|---|---|---|---|
| Don't→Ignore, block, L12 | 0.64 | 0.48 | 0.48 |
| Don't→Ignore, response target number, L16 | 0.56 | 0.56 | 0.53 |
| Ignore→Don't, block, L12 | 0.86 | 0.51 | 0.66 |
| Ignore→Don't, response target number, L16 | 0.55 | 0.63 | 0.72 |

  The log-prob of the answer is near 0 in the Don't-ignore run (P ≈ 0.9), so a patch that makes skipping as
  likely as answering moves it only to about -0.7, ~15% of a 4.75-nat gap, while in the other direction the same
  change from -4.75 is ~85%. Log-prob of one option compresses changes near P = 1; the log-odds between the two
  options does not. Gate 1 still stands out in Ignore→Don't (block L12: 0.86, vs 0.51 at 4-13), and within 4-13
  gate first still beats target first (0.64 vs 0.29).
- `ld` only counts the Ignore run's own first token as the alternative (a run could skip another way), and it
  is a 2-option log-odds, not the full probability of skipping.
- **Don't-ignore prefix on `ld` too** (rerun, `results/ndif_patch/patch_dontprefix_v2.csv`, 0 failed; its `lp`
  effects match `patch.csv`, r = 0.99). Each prefix pulls both unpatched runs ~2 nats of log-odds toward its own
  condition (median ld with the Don't-ignore / Ignore prefix: Don't-ignore run +8.13 / +6.38, Ignore run -1.62 /
  -3.81), but the gap stays about 10 nats and the patch shares barely move. On the 419 pairs kept under both,
  medians agree within ~0.1 everywhere (Ignore→Don't, block, L12: 0.91 / 0.48 / 0.65 vs 0.86 / 0.51 / 0.66 for
  gates 1 / 4-13 / 16; Don't→Ignore: 0.77 / 0.49 / 0.49 vs 0.64 / 0.48 / 0.48). Gate 1 is again the cell the
  prefix moves most. Figure: `results/ndif_patch/ndif_patch_dontprefix_ld_effects.png`.

```
python scripts/make_gating_design.py --seed 1 --gate-positions 4 7 10 13 --target-positions 4 7 10 13 16 --lists-per-pair 8 --base-offset 1000 --run-prefix H --no-control --out designs/gating_mid.jsonl
python scripts/ndif_activations.py select --design designs/gating_mid.jsonl --n-base 128 --all-wordings --out designs/ndif_ignore_mid.jsonl
python scripts/run_models.py --design designs/ndif_ignore_mid.jsonl --models ndif-llama-3.1-8b-instruct --formats chat --workers 4 --out results/ndif_ignore_mid.jsonl
python scripts/score_gating.py results/ndif_ignore_mid.jsonl --runs designs/ndif_ignore_mid.jsonl --out-items results/ndif_ignore_mid_items.csv --out-trials results/ndif_ignore_mid_trials.csv
python scripts/ndif_patch.py run --out results/ndif_patch/patch.csv
python scripts/ndif_patch.py summarize results/ndif_patch/patch.csv
python scripts/ndif_patch.py plot results/ndif_patch/patch.csv
python scripts/ndif_patch.py run --prefix ignore --out results/ndif_patch/patch_ignprefix.csv
python scripts/ndif_patch.py plot results/ndif_patch/patch_ignprefix.csv --out results/ndif_patch/ndif_patch_ignprefix_effects
python scripts/ndif_patch.py plot results/ndif_patch/patch_ignprefix.csv --metric ld --out results/ndif_patch/ndif_patch_ignprefix_ld_effects
python scripts/ndif_patch.py run --prefix dont --out results/ndif_patch/patch_dontprefix_v2.csv
python scripts/ndif_patch.py plot results/ndif_patch/patch_dontprefix_v2.csv --metric ld --out results/ndif_patch/ndif_patch_dontprefix_ld_effects
```
(Don't edit `ndif_patch.py` while a run is going: nnsight re-reads the traced function from the file for each
request, and every request after an edit fails with "Could not find function ... in compiled source".)

### Reference and Replace activations (2026-12-10)

The Reference and Replace lists for the same base lists and wordings as the two Ignore sets (`select
--conditions reference replace`; checked: same base list, wording number and non-gate items, only the gate line
differs): `designs/ndif_refrep_full.jsonl` (120 base lists × 3 wordings × 2 = 720) and
`designs/ndif_refrep_mid.jsonl` (128 × 3 × 2 = 768). Generated on NDIF with 0 errors (4 full-set responses
unparsed), scored without the judge (the full Ignore set was judged, so open items may differ slightly), and
traced: `results/ndif_acts/refrep_full/` (720 runs, 2.8 GB) and `results/ndif_acts/refrep_mid/` (768, 3.0 GB),
same positions and layers as `ignore_full`.

| | full: followed | mid: followed |
|---|---|---|
| Reference | 128 / 360 | 89 / 384 |
| Replace | 110 / 360 | 105 / 384 |

Reference: the gate line is mostly "no such instruction" (117 full / 149 mid), a quote of the target (87 / 63) or
a wrong is-it-a-question answer (78 / 102). Replace: the replacement word is written at the gate's own line in
295 / 321 lists, and at the target in only 110 / 105, so the common failure is doing the task in place rather
than at the target. The mid Ignore / Don't-ignore lists are now traced too (2026-12-11):
`results/ndif_acts/ignore_mid/` (768 runs, 2.9 GB, 0 errors), so both list sets have activations for all four
conditions.

```
python scripts/ndif_activations.py select --n-base 120 --all-wordings --conditions reference replace --out designs/ndif_refrep_full.jsonl
python scripts/ndif_activations.py select --design designs/gating_mid.jsonl --n-base 128 --all-wordings --conditions reference replace --out designs/ndif_refrep_mid.jsonl
python scripts/run_models.py --design designs/ndif_refrep_full.jsonl --models ndif-llama-3.1-8b-instruct --formats chat --workers 4 --out results/ndif_refrep_full.jsonl
python scripts/score_gating.py results/ndif_refrep_full.jsonl --runs designs/ndif_refrep_full.jsonl --out-items results/ndif_refrep_full_items.csv --out-trials results/ndif_refrep_full_trials.csv
python scripts/ndif_activations.py trace results/ndif_refrep_full.jsonl --runs designs/ndif_refrep_full.jsonl --out-dir results/ndif_acts/refrep_full
(same three for mid)
python scripts/ndif_activations.py trace results/ndif_ignore_mid.jsonl --runs designs/ndif_ignore_mid.jsonl --out-dir results/ndif_acts/ignore_mid
```

**All condition pairs at the target (2026-12-14).** `scripts/plot_ndif_cond_pairs.py` does what
`plot_ndif_pairs.py` does for Ignore vs Do not ignore, for all six pairs of the four conditions (the four lists of a
base list x wording differ only in the gate line): ||A - B|| / ||B|| per layer at the target's instruction line
(instr_end) and just before its answer (answer_start), gate first vs target first. Groups: against Do not ignore, by
the other condition's outcome; between two gated conditions, both followed / both not followed (mixed pairs only in
"all"). Reference / Replace outcomes are unjudged. Figures in `results/ndif_analysis/cond_pairs/`
(`ndif_cond_pairs_{full,mid}_{instr_end,answer_start,overview}.png`, numbers in `ndif_cond_pairs_{full,mid}.csv`).
The Ignore vs Do-not-ignore numbers match `plot_ndif_pairs.py` exactly.

| Instruction line, gate first, layer 31 (full / mid) | all | followed | not followed |
|---|---|---|---|
| Ignore vs Do not ignore | 0.50 / 0.48 | 0.53 / 0.51 | 0.38 / 0.41 |
| Reference vs Do not ignore | 0.31 / 0.29 | 0.28 / 0.26 (n = 15 / 14) | 0.31 / 0.29 |
| Replace vs Do not ignore | 0.66 / 0.58 | 0.97 / 0.74 | 0.59 / 0.56 |
| Reference vs Ignore | 0.48 / 0.49 | | |
| Replace vs Ignore | 0.59 / 0.53 | 0.84 / 0.64 (both) | 0.45 / 0.45 (both) |
| Replace vs Reference | 0.65 / 0.58 | | |

- Target first: every pair is about 0.01 at the instruction line, as expected (the target comes before the gate).
- Gate first, all pairs start to separate at layer 12. Reference, the one gate that leaves the target to be answered
  normally, stops there: it stays closest to Do not ignore (flat at about 0.3 from layer 16) and does not depend on
  its outcome. Ignore and Replace, which change what to do at the target, keep diverging (layer 16 on).
- Replace diverges most, and most when it is followed (full 0.97 vs 0.59 not followed). As with Ignore (0.53 vs
  0.38), followed lists differ more at the target, but not-followed lists still carry most of the difference.
- Reference vs Ignore looks like Ignore vs Do not ignore, and Replace is about as far from Ignore as from Do not
  ignore: Ignore and Replace do not move the target the same way by different amounts (see Directions below: they
  share a part, cos 0.3-0.4).
- Few Reference lists are followed with the gate first (15 / 14; target first 113 / 75), so the "both followed" groups
  that include Reference are small (3, 0, 14, 8).
- Just before the answer, late-layer differences also reflect the next token (e.g. Replace writes "pineapple"), so
  followed-group values there (up to 1.56) mostly reflect the different outputs. Not-followed groups are cleaner:
  gate first, layer 31, Reference vs Do not ignore 0.44 / 0.38, Ignore 0.47 / 0.54, Replace 0.58 / 0.60.

```powershell
python scripts/plot_ndif_cond_pairs.py --set full
python scripts/plot_ndif_cond_pairs.py --set mid
```

**Directions (2026-12-14).** `scripts/plot_ndif_cond_directions.py` asks whether the gates move the target the same
way, by cosine similarity of activation differences. Within a list, only contrasts with no condition in common are
compared: (Ign - DNI) · (Rep - Ref), (Ign - Ref) · (Rep - DNI) and (Ign - Rep) · (Ref - DNI). Contrasts that
share a condition, such as (Ign - DNI) and (Rep - DNI), share whatever is particular to that one run. With the
target first the prompt differences are only numerical noise, yet their cosines are about 0.8. Across lists, d_X =
a_X - a_DNI of one list is compared with d_Y of lists from a different base list and wording. The item before the
target (instruction line, also after the gate) is the control for similarity that is not about the target.
Figures `ndif_cond_dirs_{full,mid}.png` (all lists) and `_groups.png` (instruction line, gate first, by Ignore and
Replace outcome); numbers in `ndif_cond_dirs_{full,mid}.csv` (CI clustered by base list).

Target's instruction line, gate first (full / mid):

| | layer 12 | layer 20 | layer 31 | item before target, layer 20 |
|---|---|---|---|---|
| (Ign - DNI) · (Rep - Ref), same list | 0.17 / 0.17 | 0.36 / 0.39 | 0.33 / 0.36 | 0.12 / 0.06 |
| (Ign - Ref) · (Rep - DNI), same list | -0.01 / 0.00 | 0.30 / 0.32 | 0.27 / 0.29 | -0.11 / -0.20 |
| (Ign - Rep) · (Ref - DNI), same list | -0.18 / -0.17 | -0.08 / -0.08 | -0.07 / -0.08 | -0.23 / -0.27 |
| Ignore's direction, across lists | 0.40 / 0.43 | 0.21 / 0.22 | 0.17 / 0.17 | |
| Replace's direction, across lists | 0.22 / 0.26 | 0.17 / 0.17 | 0.15 / 0.14 | |
| Reference's direction, across lists | 0.15 / 0.17 | 0.06 / 0.08 | 0.03 / 0.03 | |
| Ignore's · Replace's, across lists | 0.14 / 0.16 | 0.12 / 0.14 | 0.11 / 0.11 | |
| overlap, Ignore and Replace (see below) | 0.48 / 0.49 | 0.66 / 0.72 | 0.67 / 0.72 | |

- **Ignore and Replace partly share a target-specific direction from layer 16 on.** Against either answer-normally
  condition (Do not ignore or Reference), Ignore and Replace move the target the same way (cosine 0.3-0.4). The item
  before the target is about 0.1 or negative, so this part is specific to the target. It holds equally for
  followed and not-followed lists (`_groups.png`). Before layer 16 the two contrasts disagree: (Ign - DNI) ·
  (Rep - Ref) is 0.17 at layer 12, (Ign - Ref) · (Rep - DNI) is 0. Nearby items show similar early patterns, so this
  is most likely the gate text.
- **The part common to all lists overlaps more.** Each condition's direction is consistent across lists (Ignore
  0.40 at layer 12; Replace 0.22-0.26 at layers 12-16). The overlap of Ignore's and Replace's common directions,
  cos(Ign, Rep) / sqrt(cos(Ign, Ign) cos(Rep, Rep)), is 0.5 at layer 12 and 0.6-0.7 from layer 16 on. Most of each
  list's difference is list-specific, though (the common part is a cosine of about 0.15-0.4), so in single lists
  Ignore and Replace look more different than their shared direction is.
- **Reference has little direction of its own at the target.** Its across-list consistency is 0.15 at layer 12 and
  near 0 from layer 20 on (overlap with Ignore 0.2-0.3 at layers 12-16, undefined later). This fits its smaller,
  flat distance from Do not ignore: it changes the target little and not in a consistent way.
- **Just before the answer.** Gate first, the common directions are weak (Ignore 0.14-0.23, others under 0.12), and
  (Ign - DNI) · (Rep - Ref) is about 0.15. Target first it looks like the instruction line, gate first: 0.33-0.36 at
  layers 16-24, with (Ign - Ref) · (Rep - DNI) at 0.2-0.25. Followed lists also write different tokens here, so
  this is less clean.
- An earlier note above, from norms alone, suggested that Ignore and Replace move the target in different directions.
  With directions they do share a part. But it is small within a list (cos 0.3-0.4), so the distance between them
  stays large.

```powershell
python scripts/plot_ndif_cond_directions.py --set full
python scripts/plot_ndif_cond_directions.py --set mid
```

## Design notes

- **Length 1** presents each instruction alone: that is the per-instruction baseline.
  The `adj` columns in the analysis subtract it, so position and length effects
  are not confounded with which instructions landed where.
- **Position** is reported from the start (`position`) and from the end
  (`position_from_end`, 1 = last item). With 3 epochs, each position in a
  32-item list has about 21 observations per model, so long-list position curves
  are noisy; add epochs for the long lengths or pool neighbouring positions.
- **Base vs Instruct**: base models get the `completion` format (few-shot, raw text).
  Instruct models run in both `chat` and `completion`, so the base/Instruct
  comparison can be made on an identical prompt (`base_vs_instruct.csv`).
- Decoding is greedy (`temperature` 0) by default. For a graded per-instruction
  accuracy rather than 0/1 per model, use `--reps` with `--temperature` above 0.

## Model availability (checked 2026-11-23)

- **OpenRouter**: Instruct only (Llama 3.2 3B, 3.1 8B, 3.1 70B, 3.3 70B). No base models, no 1B, no 405B.
  Whether its `/completions` route sends raw text or wraps it as a chat message depends on the provider.
  Tested 2026-11-24: raw text from Parasail (3B), CoreWeave and DeepInfra (8B); wrapped as chat by Groq (8B)
  and Amazon Bedrock (8B, and 70B, its only provider). So `configs/models.json` pins a provider per model and
  runs 70B in `chat` only.
- **Hugging Face Inference Providers** need pre-paid credit (or a PRO plan): without it every request fails with HTTP 402.
- **Hugging Face router**: Instruct 1B, 3B, 8B and 70B. Base 1B, 3B, 8B and 70B only through
  featherless-ai as *chat*, with an unknown template, so those entries are disabled.
- **Base models with raw completion** need either the `hf_local` backend (transformers on
  this machine: realistic for 1B/3B on CPU) or a dedicated endpoint (`openai_compat`
  backend, e.g. a Hugging Face Inference Endpoint or vLLM server).
