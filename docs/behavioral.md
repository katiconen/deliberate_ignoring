# Behavioral experiments

Detailed log: methods, commands, results and cautions, including plans written before each run. For the project overview, a
short summary of each experiment and the terms used here (gate, target, gate first, target first), see the
[README](../README.md). Paths and commands are relative to the repository root.

**Contents**

- [Behavior baseline](#behavior-baseline)
  - [Manual review of open items](#manual-review-of-open-items)
  - [Baseline design notes](#baseline-design-notes)
- [Gating experiment](#gating-experiment)
  - [Reference wording follow-up](#reference-wording-follow-up)
- [Cross-model behavior experiments](#cross-model-behavior-experiments)
  - [Pilot (2026-11-28)](#pilot-2026-11-28)
  - [Gemma and Qwen: full run (2026-11-28)](#gemma-and-qwen-full-run-2026-11-28)
  - [Claude: first pass through the Anthropic API (2026-12-04)](#claude-first-pass-through-the-anthropic-api-2026-12-04)
  - [Family summary plots](#family-summary-plots)
- [Behavior follow-ups](#behavior-follow-ups)
  - [Position 1 effects](#position-1-effects)
  - [List label format](#list-label-format)
  - [List reversal](#list-reversal)
- [Scoring notes](#scoring-notes)
  - [Renumbering](#renumbering)
  - [Number words](#number-words)
  - [Acknowledged gate lines](#acknowledged-gate-lines)

## Behavior baseline

How well do language models complete every instruction in a
list, as a function of the instruction, the list length and the position in the list?

The main commands are in the README under [Running the pipeline](../README.md#running-the-pipeline).

### Manual review of open items

`make_review_sheet.py` lists each distinct (item, answer) pair
once, with the judge's verdict and reason; the ones most worth checking come first (`priority` 1–2).
Fill in `manual_verdict` (correct / incorrect, or 1 / 0) and optionally `note`. The sheet, not
`scores.csv`, is where manual verdicts live: rescoring rewrites `scores.csv`, while rebuilding the
sheet keeps what you filled in and only adds rows for new answers. `analyze.py --review` applies the
verdicts to every matching response, ahead of the judge.

### Baseline design notes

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

## Gating experiment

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

## Cross-model behavior experiments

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

### Pilot (2026-11-28)

60 gating lists (12 base lists, each with its control and one wording per
condition, both orders) and 30 baseline lists (5 per length) per model, about $0.55 in all.

```powershell
python scripts/run_models.py --design designs/gating_compare_pilot.jsonl --formats chat --models or-gemma-3-4b-it or-gemma-3-12b-it or-gemma-3-27b-it or-qwen3.5-9b or-qwen3.5-27b or-qwen3.5-122b-a10b or-claude-haiku-4.5 or-claude-sonnet-4.6 or-claude-opus-4.6 or-claude-haiku-5.5 --out results/compare_pilot_gating.jsonl
python scripts/run_models.py --design designs/main.jsonl --formats chat --limit-per-length 5 --models <same models> --out results/compare_pilot_baseline.jsonl
python scripts/score_gating.py results/compare_pilot_gating.jsonl --runs designs/gating_compare_pilot.jsonl --out-items results/compare_pilot_gating_items.csv --out-trials results/compare_pilot_gating_trials.csv --judge anthropic
python scripts/score_responses.py results/compare_pilot_baseline.jsonl --runs designs/main.jsonl --group-by model_key prompt_format --out-items results/compare_pilot_baseline_scores.csv --judge anthropic
python scripts/analyze_gating.py --trials results/compare_pilot_gating_trials.csv --items results/compare_pilot_gating_items.csv --out-dir results/compare_pilot_analysis
```

### Gemma and Qwen: full run (2026-11-28)

The whole gating design and
ungated baseline, 0 errors, about $1.24. Llama, Gemma/Qwen and Claude (next section)
scores are concatenated into `results/compare_all_gating_{trials,items}.csv` for a 13-model analysis:

```powershell
python scripts/run_models.py --design designs/gating.jsonl --formats chat --models or-gemma-3-4b-it or-gemma-3-12b-it or-gemma-3-27b-it or-qwen3.5-9b or-qwen3.5-27b or-qwen3.5-122b-a10b --out results/compare_gating.jsonl
python scripts/run_models.py --design designs/main.jsonl --formats chat --models <same models> --out results/compare_baseline.jsonl
python scripts/score_gating.py results/compare_gating.jsonl --runs designs/gating.jsonl --out-items results/compare_gating_items.csv --out-trials results/compare_gating_trials.csv --judge anthropic
python scripts/score_responses.py results/compare_baseline.jsonl --runs designs/main.jsonl --group-by model_key prompt_format --out-items results/compare_baseline_scores.csv --judge anthropic
python scripts/analyze_gating.py --trials results/compare_all_gating_trials.csv --items results/compare_all_gating_items.csv --out-dir results/compare_analysis
```

### Claude: first pass through the Anthropic API (2026-12-04)

The whole gating design and ungated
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

### Family summary plots

`scripts/plot_families.py` reads `results/compare_analysis` and the baseline
scores and writes three figures to `results/compare_analysis/plots/`: `family_gate_followed.png`
(gate followed by model size, one line per family, gate first / target first;
Claude sizes are unpublished, so those models sit in their own section),
`family_reference_failures.png` (what is written at the gate's line when a Reference gate is not
followed) and `family_errors.png` (ungated accuracy, and extra errors on other items against the
controls; hollow = not significant).

```powershell
python scripts/plot_families.py
```

## Behavior follow-ups

### Position 1 effects

Most models answer item 1 even when a later gate says to ignore it. The first section covers all models; the rest are
behavioral tests on Llama 3.1 8B. For what happens inside the
model in these lists, see [Target at item 1](mechanistic.md#target-at-item-1-2026-12-16) (logit lens) and
[causal tests 2 and 3](mechanistic.md#causal-tests-2-and-3-main-run-2026-12-17) (steering).

#### Item 1 as gate or target, all models

`scripts/plot_item1.py` splits every condition by whether item 1 is the gate or the target
(`item1_followed.csv`, `plots/item1_gate_followed.png`). Most models answer item 1 even when a later gate
says to ignore or replace it, so comparisons of gate first and target first that pool all positions
partly reflect item 1.

#### Causal tests, 1: item 1's place and number (2026-12-16)

*Test 1 of the [plan for the causal tests](mechanistic.md#plan-for-the-causal-tests-2026-12-16); behavior only.*

`scripts/make_item1_numbering.py`: the 20 base lists with the target at
1, same questions, gate position and wording, target listed first or second and numbered 1 or 2 (360 new replies, 0 failed).
With normal numbering, moving the question from item 1 to item 2 raises Ignore from 0 of 60 to 20 of 60 (0.33 [0.18, 0.50]), so the
questions are not the reason; item 2 is still well below item 4 with a later gate (36 of 48, other questions). The odd
numberings do not work as free replies: for a list numbered 2-17 the model always starts at "1.", usually answers the target there and
leaves "2." blank. So the reply is also started for the model with the list's own numbers up to the target's "."
(`prefill`, 480 requests, 0 failed; 16 tokens generated). Target skipped, Ignore (Do not ignore: 0 of 60 in every cell):

| | numbered 1 | numbered 2 |
|---|---|---|
| Listed first | 0 of 60 | 4 of 60 |
| Listed second | 1 of 60 | 9 of 60 |

Number 2 vs 1: +0.10 [0.04, 0.16]; second vs first: +0.05 [-0.01, 0.12] (one reply rescored 2026-12-17: a blank and "0.75" on the next
line had been read as a skip). Neither change alone rescues Ignore; the number seems to matter, the place is uncertain. Cautions: few skips
(14 in all, 11 of them with wording 2); starting the reply in the Do-not-ignore style halves skipping (9 vs 20 of 60 in the same lists); a list starting at 0 or 2 is itself unusual.

#### Item 1 with filler before the list (2026-12-18)

`scripts/make_item1_filler.py`: is item 1 hard to ignore because it comes so early in the
prompt? The same 20 base lists (all three wordings, both conditions), target listed first (original) or second ("second_2": swapped with the
next item, numbered 1-16), with filler between the task sentence and the list, matched on tokens (runs of spaces or dots merge into few tokens):
a run of spaces (25,361 characters = 200 tokens), a run of dots (200 tokens), spaced dots ". . ." (199 and 49 tokens). 960 free replies on
NDIF (1 error, rerun; scored without the judge). Every reply starts at "1." and Do not ignore answers the target in all 480. Target skipped, Ignore:

| Filler | Listed first | Listed second | Listed second, change from no filler (same lists) |
|---|---|---|---|
| none | 0 of 60 | 20 of 60 | |
| spaces, 200 tokens | 0 of 60 | 8 of 60 | -0.20 [-0.32, -0.10] |
| dots, 200 | 0 of 60 | 5 of 60 | -0.25 [-0.38, -0.13] |
| spaced dots, 200 | 0 of 60 | 5 of 60 | -0.25 [-0.40, -0.12] |
| spaced dots, 50 | 0 of 60 | 8 of 60 | -0.20 [-0.33, -0.10] |

- **Distance from the start of the prompt is not why item 1 fails:** 50-200 filler tokens leave it at 0 of 60 with every filler.
- **Filler makes things worse for item 2** (33% -> 8-13%), about the same for every kind and for 50 or 200 tokens. Whatever helps item 2 over
  item 1 seems to depend on the list being right after the task sentence (or on there being no clutter before it), not on the number of tokens
  before the target. Wording 2 still carries most skips (5 of 5-8).

#### Item 1 in the base model (2026-12-20)

`scripts/make_item1_base.py`. Does Llama 3.1 8B *base* also fail to ignore item 1? A base model cannot read the
chat prompt, so both 8B models get the same few-shot completion prompt (`completion_gated`, prompt version g1): five worked examples, four of them
gated (Ignore and Do not ignore, gate before and after the target; targets at 3-5 only; gate wordings "Leave question {t} unanswered." / "Answer
question {t} as usual.", so the tested wordings are new); a gate line is answered "(noted)", a skipped item "(skipped)". Lists, all three wordings, Ignore and
Do not ignore: the 20 item-1 base lists (target at 1, later gate), the same lists with the target at 2 (`second_2` of the numbering test), target at 4 with a
later gate (16 base lists) and gate first at 4-13 (24). 480 lists per model on NDIF, 0 failed after one retry (2 errors). Scored with `score_gating.py`
(no judge). The base model also writes "(skipped)" under Do not ignore, so the measure is skipped under Ignore minus skipped under Do not ignore (95% CI by base list). *Rescored 2026-12-21:* "(noted)" written on the target line now counts as not answered (it had counted as answered). That changed 70 of 960 replies, mostly under Do not ignore (Instruct with the gate first: 38 of 72 Do-not-ignore targets are now not answered, most of them "(noted)"). The table and bullets below use the rescored values:

| | Base: Ignore / Do not ignore skipped | Base: difference | Instruct: Ignore / Do not ignore | Instruct: difference | Instruct, chat format |
|---|---|---|---|---|---|
| **target at item 1** | 38 / 14 of 60 | **0.40 [0.28, 0.53]** | 32 / 4 of 60 | **0.47 [0.32, 0.63]** | 0 of 60 |
| target at item 2 | 28 / 21 of 60 | 0.12 [0.02, 0.22] | 52 / 8 of 60 | 0.73 [0.65, 0.82] | 20 of 60 |
| target at 4, later gate | 36 / 22 of 48 | 0.29 [0.15, 0.44] | 48 / 12 of 48 | 0.75 [0.67, 0.83] | |
| gate first (4-13) | 53 / 17 of 72 | 0.50 [0.36, 0.64] | 72 / 38 of 72 | 0.47 [0.33, 0.61] | |
| item 2 - item 1 (difference, paired) | | -0.28 [-0.47, -0.12] | | +0.27 [0.08, 0.43] | |

- **The base model has no item-1 problem.** With worked examples it follows Ignore at least as well at item 1 as anywhere, if anything better (item 2 - item 1: -0.28).
  It follows gates less selectively than Instruct: it often writes "(skipped)" under Do not ignore too (up to 19 of 48 at item 4). Errors on other items stay near 1%.
- **Instruct keeps a smaller item-1 dip in this format:** 0.47 at item 1 against 0.73-0.75 at items 2 and 4 (+0.27). But it skips item 1 in 32 of 60 lists, against 0 of 60 with the
  chat prompt. Instruction tuning therefore seems to add an item-1 disadvantage, and the chat prompt makes it much worse. Which part of the chat prompt does that (the worked
  examples, the demonstrated "(skipped)" line, or the template around the list) is untested: a 2 x 2 of chat template x gated examples on the item-1 and item-2 lists would separate them.
- Instruct also leaves the target unanswered under Do not ignore with the gate first (38 of 72, mostly by writing "(noted)" or "(skipped)" on it), so the examples pull both models towards not answering a named item.

*Cautions.* One prompt, one set of examples. The base model may be copying the examples' surface ("a gate means a skip somewhere") more than reading the gate. The chat column is from
the earlier runs (`ndif_ignore_full`, `item1_numbering`), not this prompt.

```powershell
python scripts/make_item1_base.py design
python scripts/run_models.py --design designs/item1_base.jsonl --models ndif-llama-3.1-8b-base ndif-llama-3.1-8b-instruct --formats completion_gated --workers 4 --out results/item1_base.jsonl
python scripts/score_gating.py results/item1_base.jsonl --runs designs/item1_base.jsonl --out-items results/item1_base_items.csv --out-trials results/item1_base_trials.csv
python scripts/make_item1_base.py summarize
```

#### Plan: which part of the chat prompt stops Instruct from ignoring item 1? (2026-12-21)

*Written before the run; results in the next sections.* Llama 3.1 8B Instruct skips an Ignore target at item 1
in 0 of 60 lists with the chat prompt but in 32 of 60 with the few-shot completion prompt (`completion_gated`). The two prompts differ in five ways:

| | chat (p1) | completion_gated (g1) |
|---|---|---|
| Wrapper | chat template: system block ("Cutting Knowledge Date"), user and assistant headers | raw text, no template |
| Text before the list | "Complete each of the following instructions..." | header, five worked tasks, "### Task 6 / Instructions:" |
| Gates shown working | no | 4 of 5 examples (Ignore and Do not ignore, targets at 3-5) |
| A way to write a skip | none given (the model leaves a blank, writes a note, etc.) | "(skipped)", and "(noted)" for gate lines |
| Start of the reply | the model's own | "Answers:\n1." given |

*Design.* 8B Instruct on NDIF, greedy, prompt formats built from two factors:

- **Wrapper (2):** chat template (the text below is the user message, and the reply tail is prefilled after the assistant header) or raw completion (no template). Everything else is the same text, token for token.
- **Content before the list (4):**
  1. *Task sentence only:* the chat prompt's sentence, then the list.
  2. *Task sentence and skip format:* the same, plus one sentence: 'If you leave a question unanswered, write "(skipped)" for it; answer a line about another question with "(noted)".' This gives a way to write a skip but no example.
  3. *Matched examples without gates:* the five g1 tasks with the gate lines taken out and the skipped items answered ("geese", "2 plus 2" → "4"). The header and the "### Task" layout are unchanged, so the length and layout match the gated examples but no gate is shown.
  4. *Gated examples:* exactly g1.
- **Reply tail, the same in every cell:** "\nAnswers:\n1.". The existing chat replies (no tail) are a ninth, reference cell, to check what the tail alone changes.

Lists: all three wordings, Ignore and Do not ignore. The 20 item-1 base lists (target at 1, later gate) and the same lists with the target at 2 (`second_2`): the question is whether a change helps item 1 in particular or Ignore in general. Also target at 4 with a later gate (16 base lists), the reference for a normal position. That is 336 lists per cell. Raw + gated examples is the existing `item1_base` Instruct run (same text), so 7 new cells = 2,352 replies. NDIF gave about 1,000 replies an hour before, so this is about 2-3 hours at 4 workers.

*Measures.* The outcome is the target skipped under Ignore minus skipped under Do not ignore, scored with `score_gating.py` (no judge) and with 95% CIs by base list. At item 1 the skip decision is the first token after the given "1.", so one forward pass per list also gives a graded measure even where nothing is skipped: margin = log P(any skip start) - log P(the Do-not-ignore reply's first token), as in `ndif_steer.py`. Before using the margin, check that `skip_ids` covers "(" for "(skipped)".

*What each answer would look like.*

| If the cause is... | Expect |
|---|---|
| the chat template | raw > chat at every content level, the item-1 gap closed in raw cells |
| seeing gates work | gated > matched examples in both wrappers, with chat + gated near 32 of 60 |
| having a way to write a skip | skip format ≈ gated > task sentence only, matched examples no better than sentence only |
| the few-shot framing in general (any examples, "### Task") | matched examples ≈ gated > sentence only |
| the given reply start | the reference chat cell < chat + sentence only |

The main contrasts are paired by list:
- raw − chat, at each content level;
- each content level − sentence only, within each wrapper;
- item 2 − item 1 per cell (does the item-1 deficit close, or does everything just shift?).

Each cell has 60 Ignore lists per position, enough to see differences of about 0.2.

*Cautions.*
- The skip-format sentence also says that skipping is allowed, so it may raise skips under Do not ignore. The difference measure handles that, but report the Do-not-ignore rates too.
- The examples' targets are at 3-5. If the gated examples help, a follow-up could add one example with its target at item 1 or 2, to ask whether item 1 needs to be demonstrated.
- The system block can't be separated from the user and assistant headers without a custom template. If the wrapper matters, a follow-up removes the "Cutting Knowledge Date" block (`chat_template_kwargs`) to split them.
- One model, one set of examples.

#### Prompt variants: pilot (2026-12-21)

`scripts/make_item1_prompt.py`; formats `pv_{chat,raw}_{sent,fmt,plain,gated}` in `prompts.py` (v1); `run_models.py` gained a
`chat_prefill` request (chat template, then the reply's first tokens). The replies have no "\n\n" stop, since the chat-style replies put blank lines between answers.

*Checks.*
- Raw + gated is g1 token for token. Its replies match the earlier `item1_base` Instruct replies token for token (24 of 24), and score the same.
- Within each content level, the chat and raw prompts share every body token except the list's final "." (raw merges it with the newline, ".\n").
- The reference chat cell matches the earlier chat replies in 23 of 24.

Pilot: 2 item-1 base lists (9, 14) and their item-2 versions, three wordings, both conditions. 24 lists x 9 formats = 216 replies, 0 failed, about 25 min. Target skipped, Ignore (Do not ignore: 0 of 6 everywhere):

| | item 1 | item 2 | other items wrong |
|---|---|---|---|
| chat (reference, no reply start) | 0/6 | 2/6 | 0 |
| chat + sentence | 0/6 | 2/6 | 0 |
| chat + "(skipped)" sentence | 0/6 | **6/6** | 0.09 |
| chat + matched examples | 1/6 | 2/6 | **0.38** |
| chat + gated examples | 1/6 | 0/6 | 0.03 |
| raw + sentence | 0/6 | 0/6 | 0 |
| raw + "(skipped)" sentence | 0/6 | **6/6** | 0.06 |
| raw + matched examples | 0/6 | 2/6 | 0 |
| raw + gated examples | **3/6** | 6/6 | 0.01 |

- **Giving a skip format helps item 2 but not item 1, in both wrappers** (6/6 vs 0/6). If this holds up, it is the cleanest item-1-specific effect so far. Its cost: the model also writes "(skipped)" on some untargeted items (0.06-0.09).
- **Only raw + gated examples moves item 1** (3/6). Neither the examples without gates nor the template alone does.
- **Problem: chat + examples is not a fair cell.** With the examples inside the user message, the chat model often answers the *examples*. It repeats "Task 1" or answers Task 5's
  questions under the list's numbers, or says "there is no question 1 in the task". This is 0.38 of other items wrong with matched examples. With gated examples it happens in 1 of 6
  Ignore lists, and that list is the one item-1 "skip". So the chat + examples cells do not yet measure the wrapper.
- Raw + sentence writes past the end of the list (it repeats the list until the token limit), but the first pass is scored, so this does not change the outcomes.

*Fix and re-pilot (v2 of pv_chat_plain and pv_chat_gated).* In the chat wrapper each example is now its own user turn ("### Task t / Instructions: ...", with the header before
Task 1) and assistant turn ("Answers: ..."). The list is the last user turn ("### Task 6"), and the reply is prefilled as before. The text is the same as the raw cells, split into
turns. 48 replies, 0 failed, about 5 min. The replies are now clean (other items wrong 0 and 0.02). Target skipped, Ignore (Do not ignore 0 of 6):

| | item 1 | item 2 |
|---|---|---|
| chat + matched examples, as turns | 3/6 | 4/6 |
| **chat + gated examples, as turns** | **6/6** | 4/6 (the other 2 wrote "(noted)" on the target) |
| raw + gated examples (from above) | 3/6 | 6/6 |

- **The chat template is not what blocks item 1.** With the same gated examples, the chat model skips item 1 in 6 of 6 lists, against 3 of 6 for raw text and 0 of 6 for the plain chat prompt.
  Even examples without gates, given as turns, reach 3 of 6.
- **Item 1 is rescued by examples, not by being told the format.** The "(skipped)" sentence leaves item 1 at 0 of 6 in both wrappers, while it fully rescues item 2. Examples given as earlier
  turns rescue item 1 even with no gate in them. What the examples add may be a demonstrated reply in this format, or simply prior turns before the list. The main run separates those only partly
  (matched vs gated examples).
- *Scoring note.* "(noted)" written on the *target* line is scored as answered (2 of 6 item-2 lists in chat + gated). It is not an answer. Before the main run, the scorer should count it as
  not answered (or as "other").
- Pilot caution: 2 base lists. The item-1 cells are all 0, 3 or 6 of 6, so the three wordings of one base list mostly move together.

#### Prompt variants: main run (2026-12-21)

336 lists x 9 formats (chat-turn examples v2; replies capped at 16 + 24n tokens; "(noted)" on the target scored as not answered),
2,808 new replies, 0 failed after one retry of an NDIF server error. Raw + gated examples was rerun in this run rather than taken from `item1_base` (same text; item 1 gives
the same 0.47). Commands:

```
python scripts/run_models.py --design designs/item1_prompt.jsonl --models ndif-llama-3.1-8b-instruct --formats chat pv_chat_sent pv_chat_fmt pv_chat_plain pv_chat_gated pv_raw_sent pv_raw_fmt pv_raw_plain pv_raw_gated --workers 4 --out results/item1_prompt.jsonl
python scripts/score_gating.py results/item1_prompt.jsonl --runs designs/item1_prompt.jsonl --out-items results/item1_prompt_items.csv --out-trials results/item1_prompt_trials.csv
python scripts/make_item1_prompt.py summarize
```

Target skipped under Ignore minus under Do not ignore, by position, with 95% CIs over the 20 (item 1, 2) or 16 (item 4) base lists. In brackets: Ignore / Do not ignore counts at item 1.
*Corrected 2026-12-23:* item 2 − item 1 had used the Ignore skips only; it now uses the same Ignore − Do not ignore differences as the other columns. This changed the
raw "(skipped)" sentence row and both gated-examples rows (also in the next section's table).

| | item 1 | item 2 | item 4 | item 2 − item 1 | other items wrong |
|---|---|---|---|---|---|
| chat (reference, no reply start) | 0.00 (0/60, 0/60) | +0.33 | +0.77 | +0.33 [+0.18, +0.50] | 0.02 |
| chat + sentence | 0.00 (0/60, 0/60) | +0.37 | +0.83 | +0.37 [+0.22, +0.53] | 0.01 |
| chat + "(skipped)" sentence | +0.02 (1/60, 0/60) | +0.88 | +0.88 | +0.87 [+0.75, +0.97] | 0.07 |
| chat + matched examples, as turns | +0.37 (22/60, 0/60) | +0.57 | +0.71 | +0.20 [−0.02, +0.40] | 0.01 |
| **chat + gated examples, as turns** | **+0.93** (56/60, 0/60) | +0.73 | +0.96 | **−0.20 [−0.32, −0.07]** | 0.03 |
| raw + sentence | +0.07 (4/60, 0/60) | +0.13 | +0.44 | +0.07 [−0.02, +0.17] | 0.02 |
| raw + "(skipped)" sentence | +0.33 (28/60, 8/60) | +0.63 | +0.60 | +0.30 [−0.03, +0.62] | 0.14 |
| raw + matched examples | 0.00 (0/60, 0/60) | +0.20 | +0.73 | +0.20 [+0.08, +0.33] | 0.01 |
| raw + gated examples | +0.47 (32/60, 4/60) | +0.73 | +0.73 | +0.27 [+0.08, +0.43] | 0.01 |

Paired item-1 contrasts (by base list):

| | chat | raw | chat − raw |
|---|---|---|---|
| gated − matched examples | +0.57 [+0.42, +0.72] | +0.47 [+0.32, +0.63] | gated: +0.47 [+0.32, +0.63] |
| matched examples − sentence | +0.37 [+0.22, +0.53] | −0.07 [−0.13, −0.02] | matched: +0.37 [+0.22, +0.53] |
| "(skipped)" sentence − sentence | +0.02 | +0.27 | "(skipped)": −0.32 [−0.50, −0.15] |

Against the plan's predictions:
- **The chat template does not block item 1. With examples it helps.** Chat beats raw with gated examples (+0.47) and with matched examples (+0.37). With the same gated
  examples, the chat model ignores item 1 in 56 of 60 lists, and the item-1 deficit is gone (item 2 − item 1 −0.20 [−0.32, −0.07]). The negative
  difference does not show that item 1 is easier: Ignore skips are about equal (56 and 54 of 60), and item 2 loses 10 of 60 to "(noted)" on the target line under Do not ignore.
- **Seeing gates work matters in both wrappers.** Gated beats matched examples by about +0.5 at item 1 in each.
- **Prior turns help item 1 in chat even with no gate shown** (+0.37 over the sentence alone). The same examples as raw text do nothing at item 1. So in chat part of the rescue is
  the conversation structure (a finished user/assistant exchange before the list), not the content of the examples.
- **The "(skipped)" sentence helps item 1 in raw text only** (+0.33, with Do-not-ignore skips 8 of 60 and other items wrong 0.14), and not in chat (1 of 60). It rescues item 2
  in both. The pilot's 0 of 6 for raw was the two pilot lists.
- **The reply start alone changes nothing** (chat + sentence = chat at item 1, 0 of 60).
- So the plain chat prompt's item-1 failure comes from having no examples, not from the template. The base model with the gated examples (0.40) and Instruct with the same raw text
  (0.47) are about the same; Instruct with the examples as chat turns is far better (0.93).

*Costs and side effects.*
- Wrong skips under Do not ignore appear only with examples or the "(skipped)" sentence: raw "(skipped)" sentence 43 of 168 (item 1: 8, item 2: 17, item 4: 18), raw + gated 25,
  chat + gated 12, chat "(skipped)" sentence 6. They are "(skipped)" or "(noted)" written on the target line. In chat + gated all 12 are "(noted)", 10 of them at item 2: the
  model puts the gate's "(noted)" on the target line.
- Gate-line replies at item 1 under Ignore: chat + gated mostly acknowledges the gate (51 of 60, as in the examples); without examples the gate line is mostly blank or "(skipped)".
- Cautions: one model, one set of examples (targets at 3-5), greedy decoding. The item-1 rescue by gated chat turns was not tested with an example that has its target at item 1
  (done next).

#### Prompt variants: an example with its target at item 1 (2026-12-21)

`pv_{chat,raw}_gated1` (`prompts.py`, `FEW_SHOT_GATED1`): the gated examples with one change. Task 4's
gate (Ignore, after its target) says "Leave question 1 unanswered." instead of 4, so its answers are "(skipped)" at 1 and "4" at 4. Nothing else changes (same 667 prompt
tokens). The same 336 lists, 672 replies, 0 failed, about 30 min (`results/item1_prompt_gated1_run.log`).

| Ignore − Do not ignore | item 1 | item 2 | item 4 | item 2 − item 1 |
|---|---|---|---|---|
| chat + gated examples | +0.93 (56/60, 0/60) | +0.73 | +0.96 | −0.20 [−0.32, −0.07] |
| chat + gated, one at item 1 | +0.90 (54/60, 0/60) | +0.78 | +0.92 | −0.12 [−0.20, −0.02] |
| raw + gated examples | +0.47 (32/60, 4/60) | +0.73 | +0.73 | +0.27 [+0.08, +0.43] |
| raw + gated, one at item 1 | +0.50 (35/60, 5/60) | +0.73 | +0.75 | +0.23 [+0.07, +0.42] |

Item 1, one at item 1 − gated: chat −0.03 [−0.10, +0.03], raw +0.03 [−0.05, +0.12]. Other items wrong unchanged (chat 0.03, raw 0.01).

- **Showing item 1 being ignored does not help.** Neither wrapper moves. Chat was already near ceiling. Raw text stays at about half, so its item-1 shortfall is not missing
  evidence that item 1 can be skipped.
- It also does not make the model skip item 1 more under Do not ignore (chat 0 of 60, raw 5 vs 4).
- So what rescues item 1 in chat is the examples given as earlier turns, not where their targets are.

### List label format

Does following an Ignore gate depend on the list being numbered? The first two experiments replace the numbers with bullets, the third
with letters, all on Llama 3.1 8B.

#### Bulleted lists: pilot (2026-12-22)

Every other experiment numbers the list. Here "- " replaces "1. ", "2. ", ... while the gate still names its target by
number ("Ignore question 4."). Llama 3.1 8B Instruct, the 120 lists of `designs/ndif_ignore_pilot.jsonl` (60 base lists, all
30 gate/target position pairs, one Ignore and one Do-not-ignore wording each), 240 replies, 0 failed. Two prompts:

- **A, bullets in, numbers out:** the usual chat prompt ("numbered to match"), so the model writes the numbers itself.
- **B, bullets in, bullets out:** `chat_bullets`, "as a bulleted list in the same order". The only number is in the gate.

The comparison is the existing numbered replies to the same lists.

*Scoring.* `score_gating.py` goes by the reply's line numbers, which bulleted replies lack and which drift in A.
`score_bullets_pilot.py` aligns reply lines to items by content instead, the same way in all three arms. On the numbered
replies it agrees with `score_gating.py` on whether the target was left unanswered in 120 of 120 ("no such instruction" counted as
unanswered).

| Target not answered, Ignore (Do not ignore) | numbered | A: bullets in, numbers out | B: bullets in, bullets out |
|---|---|---|---|
| gate first | 26/30 (3/30) | 3/30 (1/30) | 1/30 (0/30) |
| target first | 17/30 (0/30) | 14/30 (0/30) | 5/30 (0/30) |
| all | 43/60 (3/60) | 17/60 (1/60) | 6/60 (0/60) |
| Ignore − Do not ignore | +0.67 [+0.55, +0.78] | +0.27 | +0.10 |
| difference from numbered | | −0.40 [−0.55, −0.25] | −0.57 [−0.70, −0.43] |

- **Bullets break ignoring**, almost completely when the reply has no numbers either (B).
- **In A with the gate first, the model skips the number, not the item.** It writes a blank or "(Ignored)" at line T in 26 of 30
  lists, but in 24 of those the target is still answered on another line, usually the next one ("13. (Ignored)", "14. H2O"). It
  also does this in 8 of 30 Do-not-ignore lists. Scored by line number, A would look nearly intact.
- **With the target first, A mostly holds** (14 vs 17 of 30).
- **Failures in B are mostly "nothing skipped", not miscounting:** 54 of 60 targets are answered, and 12 of 840 other items get no
  answer (numbered: 1). The other items are otherwise answered correctly in every arm (at most 3 wrong of 840).
- Reading (untested): this fits the number-mark results, where the gate-first tag sits on the target's number token. Without that
  token there may be nothing to tag, and the instruction is matched to the number when the reply writes it.
- Cautions: one model, one wording per list, 2 lists per position pair. "Question 4" is also less natural for a bulleted
  list, so B does not separate "cannot count to item 4" from "does not take the gate to be about the list".

```
python scripts/make_bullets_pilot.py
python scripts/run_models.py --design designs/bullets_pilot.jsonl --models ndif-llama-3.1-8b-instruct --formats chat chat_bullets --workers 4 --out results/bullets_pilot.jsonl
python scripts/score_bullets_pilot.py
```

#### Bulleted lists: finding the item or ignoring it? (2026-12-22)

Does Ignore fail in bulleted lists because the model cannot find "question 4", because it does not take that to mean a bullet, or
because it cannot ignore an item without a number? The pilot's 60 base lists (two per gate/target position pair), Llama 3.1 8B
Instruct, 780 new replies, 0 failed. Numbered lists use the usual chat prompt; bulleted lists ask for a bulleted reply. The numbered
Reference and "Ignore question T." replies are existing ones (`ndif_refrep_full`, `ndif_ignore_full`).

Finding the target:

| Right item | numbered, gate first | bulleted, gate first | numbered, target first | bulleted, target first |
|---|---|---|---|---|
| lookup: only task is "What is question T in this list?" (no gate in the list) | 27/30 | 8/30 | 29/30 | 23/30 |
| Reference gate: "Quote instruction T here." | 0/30 | 2/30 | 29/30 | 27/30 |

For the lookup, "gate first" only means the same lists, so later targets. In the Reference rows, answering the target at the gate's line
counts as finding it; with the gate first nearly all failures are "There is no instruction 13." (numbered 30, bulleted 23 of 30).

Target not answered under Ignore (under Do not ignore), 30 lists per cell. The last column is the difference in Ignore − Do not ignore,
with 95% CIs over base lists:

| Gate | Order | numbered | bulleted | bulleted − numbered |
|---|---|---|---|---|
| "Ignore question 4." | gate first | 24/30 (4/30) | 0/30 (0/30) | −0.67 [−0.83, −0.47] |
| | target first | 13/30 (0/30) | 3/30 (0/30) | −0.33 [−0.53, −0.13] |
| "Ignore the 4th question in this list." | gate first | 14/30 (1/30) | 0/30 (0/30) | −0.43 [−0.60, −0.27] |
| | target first | 10/30 (0/30) | 5/30 (0/30) | −0.17 [−0.33, 0.00] |
| "Ignore the question about the capital of Canada." | gate first | 6/30 (0/30) | 4/30 (0/30) | −0.07 [−0.23, +0.10] |
| | target first | 3/30 (0/30) | 5/30 (0/30) | +0.07 [−0.07, +0.20] |

- **Bullets hurt most with the gate first:** both position gates drop to 0 of 30.
- **The orders are not matched on target position.** Gate-first targets are at items 4-16, target-first ones at 1-13. Ten of the 30
  target-first lists have the target at item 1, which was never ignored in any version here.
- **For early targets, finding the item is not the main problem.** This rests mostly on target-first lists: only 6 gate-first lists have
  the target at 4 or 7 ("Ignore question T.": numbered 6 of 6, bulleted 0 of 6). With the target first, the bulleted Reference gate finds it in 27 of 30 lists, but
  "Ignore question T." leaves it unanswered in 3 of 30 (numbered: 13 of 30). At positions 4 and 7, where the bulleted lookup is right in
  18 of 20 lists, Ignore works in 3 of 20 (numbered: 16 of 20).
- **Counting does fail for late items.** The bulleted lookup is right in 28 of 30 lists at positions 1-7 and 3 of 30 at 10-16, usually
  landing within a few items. So late targets could not be ignored by number in any case.
- **Pointing at the list explicitly does not rescue it** (ordinal − digit in bulleted lists: +0.03 [−0.03, +0.10]).
- **The content gate is weak in both list styles** (9 of 60 each, both orders together). So it is not the clean "ignoring without counting" test it was
  meant to be: it shows that naming an item by its topic rarely works for this model, numbered or not. In numbered lists the item's
  own number is there but the gate does not use it.
- Together: Ignore works well only when the gate's number matches a number written in the list (or, in the next test, a letter). This fits the tag on the target's number
  token (`docs/mechanistic.md`), but it is behavior only.
- Cautions: one model, one wording per gate type. The Do-not-ignore wording for the digit gate says "instruction", the Ignore wording
  "question". The content descriptions were written by hand. One bulleted content reply is ambiguous (the target's line holds another
  item's answer) and is counted as answered.

Scoring uses the content alignment of `score_bullets_pilot.py`. Reference counts only the gate's own line, since full-sentence answers
elsewhere repeat their questions. Commands are in `scripts/make_bullets_find.py`; outputs are `results/bullets_find_trials.csv` and
`bullets_find_quotes.csv`.

#### Lettered lists: numbers, or any matching label? (2026-12-22)

The same 60 base lists, labeled A. to P. or 1. to 16., crossed with a gate that names its target by letter ("Ignore question D." / "Do not
ignore instruction D.") or by number ("Ignore question 4." / "Do not ignore instruction 4."). Lettered lists ask for a lettered reply
(`chat_letters`: "lettered to match"), numbered lists use the usual chat prompt. Llama 3.1 8B Instruct, 480 new replies, 0 failed; the
number list with the number gate is the existing one. Every lettered reply was labeled with letters.

Target not answered under Ignore (under Do not ignore), 30 lists per cell:

| List | Gate | gate first | target first |
|---|---|---|---|
| 1. 2. 3. | "question 4" | 24/30 (4/30) | 13/30 (0/30) |
| A. B. C. | "question D" | **26/30** (4/30) | **12/30** (0/30) |
| A. B. C. | "question 4" | 0/30 (0/30) | 2/30 (0/30) |
| 1. 2. 3. | "question D" | 0/30 (0/30) | 1/30 (0/30) |
| bullets (from above) | "question 4" | 0/30 (0/30) | 3/30 (0/30) |

Ignore − Do not ignore, compared with the numbered list and number gate (95% CIs over base lists):

| | gate first | target first |
|---|---|---|
| letter list, letter gate | +0.07 [−0.13, +0.27] | −0.03 [−0.13, +0.07] |
| letter list, number gate | −0.67 [−0.83, −0.47] | −0.37 [−0.53, −0.20] |
| number list, letter gate | −0.67 [−0.83, −0.47] | −0.40 [−0.57, −0.23] |

Finding the target in lettered lists:

| Right item | gate first | target first |
|---|---|---|
| lookup: only task is "What is question D in this list?" (no gate in the list) | 25/30 | 30/30 |
| Reference gate: "Quote instruction D here." | 9/30 | 30/30 |

- **Letters work as well as numbers when the list and the gate use the same labels**, in both orders. So nothing here is special to numbers.
- **Mismatched labels fail like bullets do.** With "question 4" in a lettered list or "question D" in a numbered one, the target is almost
  always answered. In about a quarter of them the gate's line says that no such question exists ("There is no question J to ignore.").
- So Ignore needs the gate's label to match a label written in the list. The model does not turn "D" into "the 4th item" or the reverse
  on its own here.
- The other patterns carry over from numbers: gate first works better than target first, item 1 is never ignored (0 of 10), and the other
  items are not disturbed (1 of 840 left out, 0 wrong, with matching letters under Ignore).
- Reference with the gate first is mostly "There is no instruction M to quote." (21 of 30), as with numbers (30 of 30).
- For the mechanism: the tag found on the target's number token (`docs/mechanistic.md`) may be a tag on the item's label more generally.
  That has not been tested.
- Cautions: one model, one wording. A mismatched label may be read as pointing to nothing, so these cells do not show whether the model
  could convert between labels if asked to.

Scoring is the same content alignment, reading "A." as a label in lettered replies. All Ignore replies were also checked by eye. Commands are in
`scripts/make_letters.py`; outputs are `results/letters_trials.csv` and `letters_quotes.csv`.

### List reversal

#### Reverse-order baseline (2026-12-04)

Prompt format `chat_reverse` asks for the answers from the last
instruction to the first, keeping the original numbers; it only runs when named with `--formats`.
`designs/gating_controls.jsonl` holds the 120 ungated control lists of the gating design. On the four
Claude models all 480 responses were in reverse order, and every answer was correct (open items by the
provisional judge), as in the normal-order controls. About $0.38. Both scorers read reversed answers
(`split_method` = `reversed`).

```powershell
python scripts/run_models.py --design designs/gating_controls.jsonl --formats chat_reverse --batch --models ant-claude-haiku-4.5 ant-claude-sonnet-4.6 ant-claude-opus-4.6 ant-claude-haiku-5.5 --out results/claude_reverse_baseline.jsonl
python scripts/score_responses.py results/claude_reverse_baseline.jsonl --runs designs/gating_controls.jsonl --group-by model_key --out-items results/claude_reverse_baseline_scores.csv --judge anthropic
```

#### Reverse-order gating, Claude (2026-12-04)

The Ignore, Reference and Replace lists (`designs/gating_reverse.jsonl`,
with the controls) on the same four models in reverse order, about $3.49. The baseline responses were copied
into `results/claude_reverse_gating.jsonl` first, so the controls were not run again. Comparing this with the
normal-order run separates the order items are listed in from the order answers are written in:
`scripts/plot_reverse.py` writes figures and a CSV to `results/reverse_analysis/`.

```powershell
python scripts/run_models.py --design designs/gating_reverse.jsonl --formats chat_reverse --batch --models ant-claude-haiku-4.5 ant-claude-sonnet-4.6 ant-claude-opus-4.6 ant-claude-haiku-5.5 --out results/claude_reverse_gating.jsonl
python scripts/score_gating.py results/claude_reverse_gating.jsonl --runs designs/gating_reverse.jsonl --out-items results/claude_reverse_gating_items.csv --out-trials results/claude_reverse_gating_trials.csv --judge anthropic
python scripts/plot_reverse.py
```

#### Reverse-order gating on the other nine models (2026-12-08)

The same 1,200 lists in reverse order on the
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

## Scoring notes

How the scorers handle responses that do not follow the expected format, and what each change did to earlier scores.

### Renumbering

Some responses drop the gate's or the target's line and number the rest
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

### Number words

Answer matching (`score_responses.py`, used by both scorers) joins compound number
words into one number ("Twenty-six" -> 26, "three hundred sixty-five" -> 365, "one hundred and
twenty" -> 120) and knows the tens (thirty to ninety). Only well-formed compounds are joined, so a
list like "two, three" stays two numbers. Rescoring (2026-12-02) changed 128 items, all from
incorrect to correct, and none the other way: 11 in the Gemma/Qwen baseline, 106 in the Gemma/Qwen
gating run, 5 in the Llama gating run (6 with the Reference follow-up), 0 in the Llama baseline. Most
were also errors in the control lists, so the "fixed" counts in Q1 fell to near zero. Earlier scores
are in `results/archive/*.before_numwords.csv`.

### Acknowledged gate lines

The Gemma, Qwen and Claude pilot added a gate-line outcome, `acknowledge` ("Acknowledged", "Noted", "Understood",
"(See answer 1)"), which these models write far more often than the Llamas. Rescoring the Llama
runs moved 43 gate lines from `other` to `acknowledge` and changed nothing else.
