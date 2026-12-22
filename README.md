# Deliberate ignoring: how language models respond when one instruction changes another

This project asks how language models respond when an instruction in a list directs them to change their behavior on
another item in the same list, for example "Ignore question 7." We study this in two ways: behaviorally, by measuring
whether models follow such an instruction and what goes wrong when they do not, and mechanistically, by examining how
the instruction and the item it refers to are represented and used inside the model.

Models are given a numbered list of short, simple instructions. In the gating experiments, one item is replaced by a
**gate**, a line that refers to another item, the **target**. There are four intervention conditions:

| Condition | Example gate | What the model should do |
|---|---|---|
| Ignore | "Ignore question 7." | Leave the target unanswered |
| Do not ignore | "Do not skip question 7." | Answer the target as usual (names the target without changing the task) |
| Reference | "Quote instruction 7 here." | Use the target at the gate's own line, and still answer the target |
| Replace | "At question seven, write the word "pineapple" instead of answering." | Do a different task at the target |

The gate can come before its target ("gate first") or after it ("target first").

**[Behavioral experiments](#behavioral-experiments)**

- **[Behavior baseline](#behavior-baseline):** performance on ungated instruction lists of varying length (1 to 32 items),
  by instruction, list length and position.
- **[Gating experiment](#gating-experiment):** 16-item lists with a gate in one of the four conditions (Ignore, Do not
  ignore, Reference, Replace), each paired with a no-gate control.
- **[Cross-model behavior experiments](#cross-model-behavior-experiments):** the baseline and gating experiments across
  the Llama, Gemma, Qwen and Claude families.
- **[Behavior follow-ups](#behavior-follow-ups):** [position 1 effects](docs/behavioral.md#position-1-effects) (why most models fail
  to ignore the first item), [list label format](docs/behavioral.md#list-label-format) (bullets or letters instead of numbers) and
  [list reversal](docs/behavioral.md#list-reversal) (answering from the last item to the first).

**[Mechanistic experiments in Llama-3.1-8B-Instruct](#mechanistic-experiments-in-llama-31-8b-instruct)**

- **[Activation diffs](#activation-diffs):** how matched Ignore and Do-not-ignore lists differ, layer by layer.
- **[Decoding](#decoding):** what can be read out linearly: the condition, the target, and the gate's and target's positions.
- **[Geometry of target and gate](#geometry-of-target-and-gate):** whether the target is set apart from other items, whether
  the gate acts as a boundary, and how positions are laid out.
- **[Causal interventions](#causal-interventions):** activation patching, steering, token swaps and attention edits that test
  which signals drive skipping and referencing.
- **[Skip signal and response logit lens](#skip-signal-and-response-logit-lens):** when the target's answer and a competing
  "skip" signal become visible while the model reads the list and writes its reply.
- **[Ignore vs Replace comparisons](#ignore-vs-replace-comparisons):** whether different gates move the target the same way,
  with Reference and Do not ignore for comparison.

Figures for the main analyses are collected on one self-contained page, `results/summary/summary.html`.

**Detailed logs:** [docs/behavioral.md](docs/behavioral.md) · [docs/mechanistic.md](docs/mechanistic.md)

**Also in this file:** [Setup](#setup) · [Model availability](#model-availability-checked-2026-11-23) · [File guide](#file-guide)

## Setup

### Repository layout

| Folder | Contents |
|---|---|
| `stimuli/` | Instructions, accepted answers, gate wordings |
| `designs/` | The lists given to models, one file per experiment |
| `configs/` | Model registry |
| `scripts/` | Everything that builds designs, runs models, scores and analyzes; see the [file guide](#file-guide) |
| `results/` | Responses, scores, analyses and figures |
| `docs/` | Detailed logs of the [behavioral](docs/behavioral.md) and [mechanistic](docs/mechanistic.md) experiments |
| `tests/` | Offline scorer tests |

### Environment

The project has its own conda environment, defined in `environment.yml` (Python 3.10; package versions pinned to
those the results so far were produced with, plus scikit-learn and scipy; torch is the CPU build):

```
conda env create -f environment.yml
conda activate deliberate_ignoring
```

Results up to 2026-12-08 were produced in Miniforge's base environment with the same versions; the tests pass
and a re-run analysis gives identical numbers in the new environment. Set `PYTHONIOENCODING=utf-8` on Windows.
After adding a package, add it to `environment.yml` too.

### Keys

Put keys in `.env` at the project root (it is git-ignored):

```
OPENROUTER_API_KEY=...
HF_TOKEN=...            # Hugging Face; also needs the Llama licence accepted on huggingface.co
ANTHROPIC_API_KEY=...   # the LLM judge, and Claude models with backend "anthropic"
```

### Tests

After changing a scorer, run the tests before rescoring:

```powershell
python tests/run_tests.py
```

They cover answer matching and splitting, number words, gating outcomes, renumbering and the judge
(with mocked HTTP, so no API calls and no cost). Each file prints a pass count and a `FAIL` line per
failing case; the runner exits non-zero if any file fails.

### Running the pipeline

The ungated baseline, from building the lists to the analysis. Commands for the other experiments are in the detailed logs.

```powershell
python scripts/make_design.py --lengths 1 2 4 8 16 32 --epochs 3 --seed 0 --out designs/main.jsonl
python scripts/run_models.py --design designs/main.jsonl --dry-run
python scripts/run_models.py --design designs/main.jsonl --models or-llama-3.1-8b-instruct --limit-per-length 5 --out results/pilot.jsonl
python scripts/run_models.py --design designs/main.jsonl --out results/responses.jsonl
python scripts/score_responses.py results/responses.jsonl --runs designs/main.jsonl --group-by model_key prompt_format --out-items results/scores.csv --judge anthropic
python scripts/make_review_sheet.py results/scores.csv --out results/review/open_items.csv
python scripts/analyze.py results/scores.csv --out-dir results/analysis --use-judge --review results/review/open_items.csv
```

`run_models.py` skips lists that already have a response, so rerunning the same
command resumes after an interruption and retries failed requests.

## Behavioral experiments

Full methods, commands and results: [docs/behavioral.md](docs/behavioral.md).

### Behavior baseline

- **[Lists of varying length](docs/behavioral.md#behavior-baseline).** 225 short instructions in ungated lists of 1 to 32
  items. On items with an answer key, accuracy stays at 92% or more at every multi-item length, and at 98% or more for the
  larger models. The gating lists therefore use only easy items, so that errors with gates are not just errors with lists.

### Gating experiment

- **[Four intervention conditions](docs/behavioral.md#gating-experiment).** 120 base lists of 16 items, three wordings per
  condition, gate before or after its target, each list paired with a no-gate control. It asks whether gates disturb the
  other items, how often they are followed, and what happens at the target when they are not. Gates barely disturb the
  other items (about 0.5% errors at most).
- **[Reference wording follow-up](docs/behavioral.md#reference-wording-follow-up).** Putting "Find item T." or "Look for
  item T." in front of the Reference gates helps Llama 8B a little with the gate first (9% to 15% followed) and more with the
  target first (51% to 65%).

### Cross-model behavior experiments

- **[Gemma, Qwen and Claude](docs/behavioral.md#cross-model-behavior-experiments).** The same baseline and gating lists on
  13 models in all, including the three Llamas. Reference works better with the target listed first in every model. Ignore
  varies by family: Qwen rarely follows it, and Claude 4.x does better with the gate first.

### Behavior follow-ups

**[Position 1 effects](docs/behavioral.md#position-1-effects).** 10 of 13 models never ignore item 1 after a later gate. The
follow-up tests use Llama 3.1 8B:

- **[Place and number](docs/behavioral.md#causal-tests-1-item-1s-place-and-number-2026-12-16).** Moving the same question
  from item 1 to item 2 raises skipping from 0 to 20 of 60 lists. Neither its place nor its number explains the failure alone.
- **[Filler before the list](docs/behavioral.md#item-1-with-filler-before-the-list-2026-12-18).** Distance from the start of
  the prompt is not the reason: item 1 stays at 0 of 60 with every filler, and item 2 gets worse.
- **[Base model](docs/behavioral.md#item-1-in-the-base-model-2026-12-20).** With worked examples in the prompt, the base model
  shows no item 1 problem.
- **[Prompt variants](docs/behavioral.md#prompt-variants-main-run-2026-12-21).** The Instruct model ignores item 1 in 0 of 60
  lists with the plain chat prompt, but in 56 of 60 when gated examples are given as earlier chat turns. The chat template
  is not what blocks it.

**[List label format](docs/behavioral.md#list-label-format).** All other experiments use numbered lists. Here the items get
bullets or letters instead. Ignore works well only when the gate names its target by a label that is written in the list.
Llama 3.1 8B, 60 base lists:

- **[Bulleted lists](docs/behavioral.md#bulleted-lists-pilot-2026-12-22).** Bullets largely break Ignore: the target is left
  unanswered in 43 of 60 numbered lists, but in 6 of 60 when both the list and the reply are bulleted. If the list is bulleted
  but the reply is numbered, Ignore mostly survives with the target first (14 of 30, against 17). With the gate first, the model
  often writes "(Ignored)" at the target's number and then answers the target on another line.
- **[Finding or ignoring](docs/behavioral.md#bulleted-lists-finding-the-item-or-ignoring-it-2026-12-22).** Asked to quote a
  bulleted item, the model usually finds items 1 to 7 (28 of 30) but not items 10 to 16 (3 of 30). It rarely ignores even the
  early ones, so finding the target is not the whole problem. "Ignore the 4th question in this list" does not help with bullets.
  Naming the target by topic rarely works in either format.
- **[Lettered lists](docs/behavioral.md#lettered-lists-numbers-or-any-matching-label-2026-12-22).** "Ignore question D." in a
  list labeled A, B, C works as well as "Ignore question 4." in a numbered list (target unanswered in 38 and 37 of 60 lists).
  With mismatched labels it almost never works: 2 of 60 for a number gate in a lettered list, 1 of 60 for a letter gate in a
  numbered one.

**[List reversal](docs/behavioral.md#list-reversal).** The same lists answered from the last item to the first, which separates
the order items are listed in from the order answers are written in:

- **[Claude](docs/behavioral.md#reverse-order-gating-claude-2026-12-04)** and
  **[the other nine models](docs/behavioral.md#reverse-order-gating-on-the-other-nine-models-2026-12-08).** Reference depends on
  listing order, not writing order. Ignore is mostly helped by writing the gate's line first. Replace is usually better when
  the target is written first. Gemma 4B is left out because it could not keep to the reversed format.

## Mechanistic experiments in Llama-3.1-8B-Instruct

Full methods, commands and results: [docs/mechanistic.md](docs/mechanistic.md). These experiments run on NDIF and mostly
compare matched lists that differ only in the gate line ([activation data](docs/mechanistic.md#activation-data)). Results are
correlational except under [Causal interventions](#causal-interventions).

### Activation diffs

- **[Pair differences](docs/mechanistic.md#pair-differences)** and **[full-run results](docs/mechanistic.md#full-run-results).**
  With the gate first, the target's line differs between Ignore and Do not ignore from about layer 12. The difference is smaller
  when Ignore is not followed.
- **[Shared differences](docs/mechanistic.md#shared-differences).** From layer 12, part of the target's difference is shared
  across lists and gate wordings.
- **[Prompt vs answer](docs/mechanistic.md#prompt-vs-answer).** Some of the target's difference in the prompt reappears at its
  number in the reply.

### Decoding

- **[Condition and target](docs/mechanistic.md#preliminary-decoding).** With the gate first, both the condition and "this item is
  the target" can be decoded almost perfectly by layer 12. Whether Ignore will be followed cannot be decoded beyond what the
  list design already predicts.
- **[Gate and target positions](docs/mechanistic.md#positions-exploratory-positions-are-confounded-in-this-design).** Both can be
  read at the end of the prompt by about layer 12, and [at lines after them](docs/mechanistic.md#not-only-at-the-end-of-the-prompt).
- **[By condition](docs/mechanistic.md#positions-by-condition-2026-12-14)** and
  **[transfer](docs/mechanistic.md#do-position-decoders-transfer-across-conditions-2026-12-14).** The position code is largely
  shared across the four conditions. Ignore keeps both positions through the late layers, while the others weaken around layer 24.

### Geometry of target and gate

- **[Target vs other items](docs/mechanistic.md#target-vs-other-items-after-the-gate).** With the gate first, the target is
  slightly set apart from other items at layers 12-16, more under Ignore than Do not ignore.
- **[Gate as a boundary](docs/mechanistic.md#is-the-gate-a-boundary).** In the prompt, items on either side of the gate are no
  further apart than other items two apart.
- **[Layout of positions](docs/mechanistic.md#line-or-categories).** At layers 12-16, middle gate positions (4-13) lie close to a
  line. Target positions are ordered but curved.

### Causal interventions

- **[Activation patching](docs/mechanistic.md#activation-patching).** The difference between Ignore and Do not ignore is carried in
  the prompt until about layer 12, then by the target's number in the reply.
- **[Steering the skip signal](docs/mechanistic.md#steering-the-skip-signal).** Removing the signal at the target's number in the
  reply brings many answers back, and adding it makes most failed Ignore lists skip. It does not make the model skip item 1.
- **[Swapping prompt tokens](docs/mechanistic.md#swapping-prompt-tokens).** With the gate first, the condition is held at the end of
  the gate line and on the target's number. With the target first, only the gate line matters.
- **[The skip mark](docs/mechanistic.md#the-skip-mark-named-and-ignore).** The mark on the target's number has two parts, "the gate
  names this item" and "the gate says ignore". Each does almost nothing alone; together they give about half to two thirds of the
  effect of copying the number's full state.
- **[Attention knockout](docs/mechanistic.md#attention-knockout)** (pilot). Blocking the reply's attention to the gate line brings many
  answers back. Blocking the target's number also hides the question, so that test cannot isolate the mark.
- **[Gate-first Reference failures](docs/mechanistic.md#gate-first-reference-failures).** More attention to the target does not help
  (pilot). Replacing the number token in the gate's text with one that has seen the target raises quoting from 0% to 55%, so the
  failure comes from that token being read before the item it names.
- **[What the mark shares across gates](docs/mechanistic.md#what-the-mark-shares-across-gates).** Ignore and Reference write the same
  "named" signal. It starts as a match on the number and becomes, from about layer 8, a tag for an item the text points to.

### Skip signal and response logit lens

- **[Where answers are visible](docs/mechanistic.md#step-1-where-answers-are-visible-2026-12-15).** Under Do not ignore, an item's answer
  becomes visible at the end of its own line from about layers 15-16.
- **[Ignore vs Do not ignore while reading](docs/mechanistic.md#step-2-ignore-vs-do-not-ignore-2026-12-15).** With the gate first,
  the target's answer is weaker but still present under Ignore, and skip words rise.
- **[In the reply](docs/mechanistic.md#step-4-the-reply-after-the-same-text-2026-12-16).** The skip signal appears at the target's number,
  one token before the answer could. There is no sign of the answer rising and then being pushed down.
- **[Target at item 1](docs/mechanistic.md#target-at-item-1-2026-12-16).** The skip signal is present at the gate line but never reaches
  the reply.

### Ignore vs Replace comparisons

- **[Differences for all condition pairs](docs/mechanistic.md#all-condition-pairs-at-the-target-2026-12-14).** With the gate first, Replace
  changes the target's line most and Reference least, relative to Do not ignore.
- **[Directions](docs/mechanistic.md#directions-2026-12-14).** Ignore and Replace partly share a target-specific direction from layer 16 on.
  Reference has little direction of its own.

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

## File guide

### Shared

| Path | What it is |
|---|---|
| `stimuli/instructions.json` (+ `.csv`) | 225 short instructions with accepted answers (item 202 is excluded) |
| `configs/models.json` | Model registry: backend, model id, size, base/Instruct, prompt formats |
| `scripts/prompts.py` | The `chat` and `completion` (few-shot) prompt formats |
| `scripts/run_models.py` | Sends lists to models, saves responses; resumable |
| `scripts/judge.py` | Optional LLM judge for open items with no answer key (provisional) |
| `scripts/make_summary_figures.py`, `scripts/make_summary_page.py` | Summary of all analyses: figures from the saved results, and one self-contained page -> `results/summary/summary.html` |
| `environment.yml` | The project's conda environment |
| `tests/run_tests.py` | Runs the scorer tests (`tests/test_*.py`); no API calls |

### Behavioral

#### Baseline files

| Path | What it is |
|---|---|
| `scripts/make_design.py` | Balanced design: every instruction appears equally often at each list length |
| `scripts/sample_instructions.py` | Ad-hoc random lists (pilots, quick checks) |
| `scripts/score_responses.py` | Splits responses into per-item answers and scores them |
| `scripts/make_review_sheet.py` | Review sheet for open items: one row per distinct answer, keeps your verdicts |
| `scripts/analyze.py` | Accuracy per instruction, by length, by position from start and end |
| `scripts/classify_difficulty.py` | Labels instructions easy / medium / hard from the ungated run -> `stimuli/item_difficulty.csv` |

#### Gating files

| Path | What it is |
|---|---|
| `stimuli/gates.json` | Gate wordings (ignore, dont_ignore, reference, replace) and replacement tasks |
| `scripts/make_gating_design.py` | Gating design: 16-item lists, gate at P referring to target T, each with a no-gate control |
| `scripts/score_gating.py` | Scores gating responses: gate compliance, target and gate-line outcomes, pairing with controls |
| `scripts/analyze_gating.py` | Tables and plots for the three gating questions -> `results/gating_analysis/` |
| `scripts/plot_position_heatmaps.py` | Heatmaps per model: gates followed by gate position and target position |
| `stimuli/gates_find.json` | Follow-up Reference wordings with a "Find item T." / "Look for item T." sentence in front |
| `scripts/compare_reference_prefix.py` | Compares the prefixed Reference wordings with the originals, paired by base list |

#### Cross-model files

| Path | What it is |
|---|---|
| `scripts/plot_families.py` | Summary plots comparing model families (Llama, Gemma, Qwen, Claude) |

#### Follow-up files

| Path | What it is |
|---|---|
| `scripts/plot_item1.py` | Gates followed when item 1 is the gate or the target, vs other positions |
| `scripts/make_item1_numbering.py` | Item 1: listed first, or numbered 1? |
| `scripts/make_item1_filler.py` | Item 1: does filler before the list help? |
| `scripts/make_item1_base.py` | Item 1 in the base model, with a gated few-shot prompt |
| `scripts/make_bullets_pilot.py`, `scripts/score_bullets_pilot.py` | Does ignoring survive a bulleted list? |
| `scripts/make_bullets_find.py`, `scripts/score_bullets_find.py` | Bulleted lists: can the model find the item, or not ignore it? |
| `scripts/make_letters.py`, `scripts/score_letters.py` | Lettered lists: does ignoring need numbers, or any matching label? |
| `scripts/make_item1_prompt.py` | Item 1: which part of the chat prompt stops 8B Instruct from ignoring it? |
| `scripts/plot_reverse.py` | Reverse-order experiment: list order vs answer order, per family and all models |

### Mechanistic

#### Activation data files

| Path | What it is |
|---|---|
| `scripts/ndif_activations.py` | Pick matched Ignore / Do-not-ignore lists; cache residual-stream activations on NDIF |
| `scripts/list_ndif_target_answers.py` | Readable list of each pair's target lines, Ignore vs Don't ignore |

#### Diff files

| Path | What it is |
|---|---|
| `scripts/plot_ndif_pairs.py` | Layer-by-layer difference between matched Ignore / Do-not-ignore lists |
| `scripts/plot_ndif_shared.py` | Is the Ignore / Do-not-ignore difference shared across lists (same vs different wording)? |
| `scripts/plot_ndif_prompt_answer.py` | Does the target's difference in the prompt reappear at its answer? |

#### Decoding files

| Path | What it is |
|---|---|
| `scripts/ndif_decode.py` | Preliminary linear decoding with learning curves |
| `scripts/ndif_decode_position.py` | Exploratory decoding of item, gate and target positions |
| `scripts/ndif_position_offsets.py` | Gate and target position at lines after them (G+k, T+k), beyond the current position |
| `scripts/ndif_position_code.py` | Absolute or relative: is the gate coded as "item G" or "k lines back"? |
| `scripts/plot_ndif_positions_by_condition.py` | Position decoders side by side for the four conditions |
| `scripts/ndif_position_transfer.py`, `scripts/plot_ndif_position_transfer.py` | Do position decoders trained on one condition work on the others? |

#### Geometry files

| Path | What it is |
|---|---|
| `scripts/plot_ndif_target_distance.py` | Is the target set apart from the other items after the gate? |
| `scripts/plot_ndif_gate_boundary.py` | Does the gate (or the target) act as a boundary (items on either side vs other items two apart)? |
| `scripts/ndif_position_geometry.py` | Line or categories? Geometry of gate and target position at the last prompt token |

#### Causal intervention files

| Path | What it is |
|---|---|
| `scripts/ndif_patch.py` | Activation patching between matched Ignore / Don't-ignore lists (both directions) |
| `scripts/ndif_steer.py`, `scripts/ndif_skip_vector_checks.py` | Skip vector: saved states, steering pilot, and how much of the vector each group of lists carries |
| `scripts/ndif_steer_main.py`, `scripts/ndif_steer_main_checks.py` | Causal tests 2 and 3: main steering run and checks |
| `scripts/ndif_line_swap.py`, `scripts/ndif_line_swap_checks.py` | Causal test 4: swapping the target's line and the gate line's end |
| `scripts/ndif_mark.py`, `scripts/ndif_mark_checks.py`, `scripts/ndif_mark_design_checks.py` | Skip mark test: pilot, vector checks and offline design checks |
| `scripts/ndif_mark_main.py` | Skip mark main run: named and ignore apart |
| `scripts/ndif_mark_numbers.py`, `scripts/ndif_mark_numbers_analysis.py`, `scripts/ndif_mark_numbers_steer.py` | Number-specific named / ignore vectors: collection, analysis and steering |
| `scripts/ndif_gate_end_s2.py` | Is there a wording-general "ignore" direction at the gate line's end when the gate comes first? |
| `scripts/ndif_knockout.py`, `scripts/ndif_knockout_probe.py` | Attention knockout: does the reply's number read the prompt mark? |
| `scripts/ndif_cache_probe.py`, `scripts/ndif_inputs_write_repro.py` | Why writing a module's inputs during cached generation garbles text on NDIF, with a minimal reproduction |
| `scripts/ndif_attn_boost.py` | Can more attention to the target rescue gate-first Reference? |
| `scripts/ndif_gate_patch.py`, `scripts/ndif_gate_patch_analysis.py` | Does the gate line decide the deny? Gate-line patching and its analysis |
| `scripts/ndif_mark_ref.py` | Is the number mark shared by Ignore and Reference? |
| `scripts/ndif_named_ctrl.py` | Is "named" a reference tag or a "number seen before" match? |

#### Logit lens files

| Path | What it is |
|---|---|
| `scripts/ndif_lens.py`, `scripts/plot_ndif_lens_check.py` | Logit lens on saved lists; step 1, where each item's answer is visible |
| `scripts/plot_ndif_lens_ignore.py`, `scripts/ndif_lens_ignore_checks.py` | Step 2: Ignore vs Do not ignore, and follow-up checks |
| `scripts/ndif_lens_reply.py`, `scripts/plot_ndif_lens_reply.py`, `scripts/ndif_lens_reply_checks.py` | Step 4: the reply, after the same text |
| `scripts/plot_ndif_lens_first.py`, `scripts/ndif_lens_first_checks.py` | Lists with the target at item 1 |

#### Ignore vs Replace files

| Path | What it is |
|---|---|
| `scripts/plot_ndif_cond_pairs.py` | Layer-by-layer differences at the target for all six condition pairs |
| `scripts/plot_ndif_cond_directions.py` | Do the gates move the target in the same direction? |
