# Mechanistic experiments in Llama-3.1-8B-Instruct

Detailed log: methods, commands, results and cautions, including plans written before each run. For the project overview, a
short summary of each experiment and the terms used here (gate, target, gate first, target first), see the
[README](../README.md). Paths and commands are relative to the repository root.

These experiments look inside one model, Llama 3.1 8B Instruct (bf16), run remotely on NDIF. Most compare matched lists
that differ only in the gate line. Results are correlational except under [Causal interventions](#causal-interventions).

**Contents**

- [Activation data](#activation-data)
  - [NDIF activations: set-up and collection (2026-12-08)](#ndif-activations-set-up-and-collection-2026-12-08)
  - [Ignore / Do not ignore: pilot run (2026-12-08)](#ignore--do-not-ignore-pilot-run-2026-12-08)
  - [Ignore / Do not ignore: full run (2026-12-08)](#ignore--do-not-ignore-full-run-2026-12-08)
  - [Ignore / Do not ignore: more lists with the gate at 4-13 (2026-12-09)](#ignore--do-not-ignore-more-lists-with-the-gate-at-4-13-2026-12-09)
  - [Reference and Replace activations (2026-12-10)](#reference-and-replace-activations-2026-12-10)
  - [What the target line looks like](#what-the-target-line-looks-like)
- [Activation diffs](#activation-diffs)
  - [Pair differences](#pair-differences)
  - [Shared differences](#shared-differences)
  - [Prompt vs answer](#prompt-vs-answer)
  - [Full-run results](#full-run-results)
- [Decoding](#decoding)
  - [Preliminary decoding](#preliminary-decoding)
  - [Positions (exploratory; positions are confounded in this design)](#positions-exploratory-positions-are-confounded-in-this-design)
  - [Not only at the end of the prompt](#not-only-at-the-end-of-the-prompt)
  - [Positions by condition (2026-12-14)](#positions-by-condition-2026-12-14)
  - [Do position decoders transfer across conditions? (2026-12-14)](#do-position-decoders-transfer-across-conditions-2026-12-14)
- [Geometry of target and gate](#geometry-of-target-and-gate)
  - [Target vs other items after the gate](#target-vs-other-items-after-the-gate)
  - [Is the gate a boundary?](#is-the-gate-a-boundary)
  - [Line or categories?](#line-or-categories)
- [Causal interventions](#causal-interventions)
  - [Activation patching](#activation-patching)
  - [Steering the skip signal](#steering-the-skip-signal)
  - [Swapping prompt tokens](#swapping-prompt-tokens)
  - [The skip mark: named and ignore](#the-skip-mark-named-and-ignore)
  - [Attention knockout](#attention-knockout)
  - [Gate-first Reference failures](#gate-first-reference-failures)
  - [What the mark shares across gates](#what-the-mark-shares-across-gates)
- [Skip signal and response logit lens](#skip-signal-and-response-logit-lens)
  - [Step 1: where answers are visible (2026-12-15)](#step-1-where-answers-are-visible-2026-12-15)
  - [Step 2: Ignore vs Do not ignore (2026-12-15)](#step-2-ignore-vs-do-not-ignore-2026-12-15)
  - [Step 4: the reply, after the same text (2026-12-16)](#step-4-the-reply-after-the-same-text-2026-12-16)
  - [Target at item 1 (2026-12-16)](#target-at-item-1-2026-12-16)
- [Ignore vs Replace comparisons](#ignore-vs-replace-comparisons)
  - [All condition pairs at the target (2026-12-14)](#all-condition-pairs-at-the-target-2026-12-14)
  - [Directions (2026-12-14)](#directions-2026-12-14)

## Activation data

### NDIF activations: set-up and collection (2026-12-08)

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

### Ignore / Do not ignore: pilot run (2026-12-08)

All 120 lists generated and traced without errors (6,571 positions, 464 MB, about
2.5 minutes of tracing). Ignore was followed in 42 of 60 lists, Do-not-ignore in 57 of 60. Check: where the
target comes before the gate, the target's `instr_end` activations are the same in the Ignore and the
Do-not-ignore list (relative difference at most 0.001, i.e. bf16 noise), as they must be, since the model has not
yet seen the gate; where it comes after, they differ more with depth (0.02 at layer 0, 0.56 at layer 31).

### Ignore / Do not ignore: full run (2026-12-08)

All 120 base lists with all three wordings: `designs/ndif_ignore_full.jsonl`, 720 lists
(360 pairs; the pilot's 120 reused), made with `select --n-base 120 --all-wordings`. NDIF returned 503s / "no GPU
nodes available" for a while; rerunning `run_models.py` picks up the missing lists. 2.7 GB in
`results/ndif_acts/ignore_full/`. Ignore followed in 236 of 360 (gate first: 144 of 180; wording 1 is followed
least, 38 of 60). The three [activation diff](#activation-diffs) scripts now default to this run and write to `results/ndif_analysis/full/`
(the pilot's figures stay in `results/ndif_analysis/`). A pair is now a base list plus a wording number
(`pair` in the index from `load()`; `outcomes()` reads gate_followed); comparisons between lists leave out
other wordings of the same base list, and bootstraps resample base lists.

```powershell
python scripts/ndif_activations.py select --n-base 120 --all-wordings --out designs/ndif_ignore_full.jsonl
python scripts/run_models.py --design designs/ndif_ignore_full.jsonl --models ndif-llama-3.1-8b-instruct --formats chat --workers 4 --out results/ndif_ignore_full.jsonl
python scripts/score_gating.py results/ndif_ignore_full.jsonl --runs designs/ndif_ignore_full.jsonl --out-items results/ndif_ignore_full_items.csv --out-trials results/ndif_ignore_full_trials.csv --judge anthropic
python scripts/ndif_activations.py trace results/ndif_ignore_full.jsonl --runs designs/ndif_ignore_full.jsonl --out-dir results/ndif_acts/ignore_full
```

### Ignore / Do not ignore: more lists with the gate at 4-13 (2026-12-09)

Usable pairs (Ignore skipped the target, Don't ignore answered it) were 57
of 60 with the gate at 1 and 43 at 16, but 25-34 at each of 4-13; a target at item 1 is never skipped. So
`designs/ndif_ignore_mid.jsonl` adds 128 new base lists (seed 1, base lists 1000+, runs named H...), gate at
4/7/10/13, target at 4/7/10/13/16, 8 per pair, all three wordings, both conditions (768 lists).
`make_gating_design.py` gained `--gate-positions`, `--target-positions`, `--base-offset` and `--run-prefix` for
this (defaults reproduce `designs/gating.jsonl` byte for byte).
Result: Ignore followed in 277 of 384 new lists, Don't ignore answered in 334. Scored without the judge, so
open non-target items have no verdict (target outcomes don't need one). Usable pairs with a clean shared
prefix, old + new: gate 1: 49, 4: 98, 7: 90, 10: 80, 13: 88, 16: 41 (446 in all). Target at 16 stays scarce for
gates 7 and 10 (5 and 8 new pairs).

```powershell
python scripts/make_gating_design.py --seed 1 --gate-positions 4 7 10 13 --target-positions 4 7 10 13 16 --lists-per-pair 8 --base-offset 1000 --run-prefix H --no-control --out designs/gating_mid.jsonl
python scripts/ndif_activations.py select --design designs/gating_mid.jsonl --n-base 128 --all-wordings --out designs/ndif_ignore_mid.jsonl
python scripts/run_models.py --design designs/ndif_ignore_mid.jsonl --models ndif-llama-3.1-8b-instruct --formats chat --workers 4 --out results/ndif_ignore_mid.jsonl
python scripts/score_gating.py results/ndif_ignore_mid.jsonl --runs designs/ndif_ignore_mid.jsonl --out-items results/ndif_ignore_mid_items.csv --out-trials results/ndif_ignore_mid_trials.csv
python scripts/ndif_activations.py trace results/ndif_ignore_mid.jsonl --runs designs/ndif_ignore_mid.jsonl --out-dir results/ndif_acts/ignore_mid
```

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

```powershell
python scripts/ndif_activations.py select --n-base 120 --all-wordings --conditions reference replace --out designs/ndif_refrep_full.jsonl
python scripts/ndif_activations.py select --design designs/gating_mid.jsonl --n-base 128 --all-wordings --conditions reference replace --out designs/ndif_refrep_mid.jsonl
python scripts/run_models.py --design designs/ndif_refrep_full.jsonl --models ndif-llama-3.1-8b-instruct --formats chat --workers 4 --out results/ndif_refrep_full.jsonl
python scripts/score_gating.py results/ndif_refrep_full.jsonl --runs designs/ndif_refrep_full.jsonl --out-items results/ndif_refrep_full_items.csv --out-trials results/ndif_refrep_full_trials.csv
python scripts/ndif_activations.py trace results/ndif_refrep_full.jsonl --runs designs/ndif_refrep_full.jsonl --out-dir results/ndif_acts/refrep_full
(same three for mid)
```

### What the target line looks like

`scripts/list_ndif_target_answers.py` writes
`results/ndif_analysis/full/ndif_target_answers.md` (and `.csv`): for every pair, the lines before, at and after
the target in both conditions (whole entries; continuation lines joined with ⏎). In Ignore lists the model almost
always writes the target's number and then leaves it blank or writes a note ("(Ignored as per instruction)"); it
drops the number (6 then 8) once. Wording 1 mostly gives notes, wordings 2 and 3 mostly blanks. Seven Don't-ignore
lists, all with the gate at 1, restate every instruction and answer on the next line; the scorer strips the
restatement, but in those runs the saved answer_end / answer_start activations sit on the restated line.

## Activation diffs

The first three sections describe the pilot (120 lists); the fourth gives the full run (720 lists).

### Pair differences

`scripts/plot_ndif_pairs.py` compares each Ignore list with its Do-not-ignore twin at the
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

### Shared differences

`scripts/plot_ndif_shared.py` takes the difference vector a_ignore - a_dont_ignore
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

### Prompt vs answer

`scripts/plot_ndif_prompt_answer.py` compares, for the same pair (gate first), the target's
difference in the prompt with its difference at the answer, by cosine similarity, against other lists as a
reference. Answer position: right after the target's number (`answer_start`, or the number's last token when
the line is empty: 15 of 30 followed Ignore lists skip the target by writing a bare "7."), 29 lists; and the end
of the answer line where both lists wrote an answer, 14 lists. Right after the number, the similarity in the
same list rises to 0.21-0.28 from layer 12 on, above other lists from layer 16 on (layer 20: 0.28 vs 0.15 same
wording, 0.11 different). The prompt-layer x answer-layer map is strongest on the diagonal (no shift to later
layers). Figures `ndif_prompt_answer_by_layer.png`, `ndif_prompt_answer_layers.png`; numbers in `ndif_prompt_answer.csv`.

### Full-run results

Results replicate the pilot. With the gate first, the target's difference in the prompt is smaller when Ignore
is not followed (layer 31: 0.38 [0.33, 0.44], n = 36, vs 0.53 [0.50, 0.56], n = 144); within the same wording and
gate/target positions, followed lists are higher in 10-11 of the 13 groups that have both outcomes (by 0.06 at
layer 12, 0.18 at layer 20, 0.13 at layer 31). The shared, wording-independent part (layer 12: 0.40 across
wordings) is as shared among not-followed lists as among followed ones (0.43 vs 0.40). With the target first the
prompt difference is about 0.01 rather than 0: numerical noise from NDIF running the same prefix in different
batches.

```powershell
python scripts/plot_ndif_pairs.py
python scripts/plot_ndif_shared.py
python scripts/plot_ndif_prompt_answer.py
```

## Decoding

### Preliminary decoding

`scripts/ndif_decode.py`: ridge probe on z-scored activations, 5 folds holding out
whole base lists, ridge strength chosen within the training folds, AUC; chance from 10 label shuffles; figures
`ndif_decode_layers.png`, `ndif_decode_learning.png`. Condition (Ignore vs Do not ignore) at the target's
instruction line, gate first: AUC 0.84 at layer 0, 0.999 at layer 12, 0.98 at layer 31; with the target first
(gate not yet read) 0.50 at every layer. Is this item the target (closed items after the gate, gate first): 0.55
at layer 0, 0.95 at layer 8, 1.00 at layers 12-16; the same before the gate with the target first is at chance.
(Targets are always closed items; with open items included the control reached 0.70 on content alone, so both
target decoders use closed items only.) Will Ignore be followed, at the last prompt token: 0.86 at layer 16,
but a probe on the design alone (wording, gate and target position) also gets 0.86, so this shows no outcome
information beyond the design. At the target's line (gate first) only 8 of 120 lists are not followed, too few
to say anything. Learning curves: condition and target are at ceiling with a quarter of the base lists; the
outcome probe still rises (0.72 / 0.78 / 0.83 / 0.86 with 25-100%) but may only be learning the design better.

### Positions (exploratory; positions are confounded in this design)

`scripts/ndif_decode_position.py`, ridge
regression, held-out R^2, figure `ndif_decode_position.png`. The current item's position is readable at every
layer (R^2 0.97-0.99; each line starts with its number, and token position grows with it). At the last prompt
token the gate's position is readable from layer 8 (0.92-0.97) and the target's from layer 12 (0.81-0.84;
the gate's text names it); a probe on the other position plus the wording gets nothing (R^2 about 0). At lines
after the gate the gate's position is readable beyond what the current position gives (0.75 at layer 12 vs 0.26),
falling to 0.42-0.52 at layers 20-28. At lines before the gate, as expected, nothing beyond the current position
(0.11-0.20 vs 0.24). At lines between the gate and the target (gate first), the target's position, already named
by the gate, is barely readable beyond the current position (0.33 at layer 12 vs 0.29; at or below elsewhere).

### Not only at the end of the prompt

`scripts/ndif_position_offsets.py` decodes the gate's and target's position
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

### Positions by condition (2026-12-14)

The four position scripts now take `--conditions` and `--tag`, so each
condition can be run on its own. All four conditions were run on the full set, 360 lists each (Ignore and Do not
ignore from `ignore_full`, Reference and Replace from `refrep_full`; same base lists and wordings). The results
are in `results/ndif_analysis/positions_by_condition/`. `scripts/plot_ndif_positions_by_condition.py` draws the
main decoders side by side (`positions_by_condition.png`). The numbers in the sections above, and in [Line or categories?](#line-or-categories), are from Ignore and Do not ignore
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

### Do position decoders transfer across conditions? (2026-12-14)

`ndif_position_transfer.py` trains each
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

## Geometry of target and gate

The geometry of the "named" and "ignore" signals on an item's number is reported with the interventions that use them:
[named and ignore apart](#main-run-named-and-ignore-apart-2026-12-17),
[number by number](#number-by-number-and-the-reply-2026-12-17),
[shared mark](#shared-mark-collection-geometry-and-pilot-2026-12-20) and
[named controls](#named-controls-stage-1-geometry-2026-12-21).

### Target vs other items after the gate

`scripts/plot_ndif_target_distance.py` (gate first, instruction lines in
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

### Is the gate a boundary?

`scripts/plot_ndif_gate_boundary.py` (gate at 4, 7, 10 or 13, both orders, item 16 left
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

### Line or categories?

`scripts/ndif_position_geometry.py` (last prompt token; one ridge direction rounded to the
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

## Causal interventions

In rough order of when they were run. The steering tests follow up on the skip signal found with the
[logit lens](#skip-signal-and-response-logit-lens), so read that section first for their motivation.

| Question | Section |
|---|---|
| Where in the prompt and reply is the condition carried? | [Activation patching](#activation-patching) |
| Does the skip signal at the target's number in the reply drive skipping? | [Steering the skip signal](#steering-the-skip-signal) |
| Which prompt tokens hold the condition? | [Swapping prompt tokens](#swapping-prompt-tokens) |
| What is written on the target's number? | [The skip mark](#the-skip-mark-named-and-ignore) |
| Does the reply read it through attention? | [Attention knockout](#attention-knockout) |
| Why does Reference fail when the gate comes first? | [Gate-first Reference failures](#gate-first-reference-failures) |
| Is the mark shared across gate types, and what counts as "named"? | [What the mark shares across gates](#what-the-mark-shares-across-gates) |

### Activation patching

#### Patching method

`scripts/ndif_patch.py`: each prompt is followed by one shared response prefix, the Don't-ignore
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

#### Patching results (2026-12-10)

446 pairs × 2 directions, 0 failed; 401 pairs kept per direction (45-46 dropped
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

#### Ignore response as the shared prefix (2026-12-10)

`run --prefix ignore`: both runs continue from the Ignore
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

```powershell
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

### Steering the skip signal

#### Plan for the causal tests (2026-12-16)

*All four tests are done. Test 1 is under [Position 1 effects](behavioral.md#causal-tests-1-item-1s-place-and-number-2026-12-16), tests 2 and 3 are in the next two sections, and test 4 is under [Swapping prompt tokens](#swapping-prompt-tokens).*

What the earlier patching already shows (Do-not-ignore prefix, `ld`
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

#### Causal tests, 2: pilot of adding and removing the skip vector (2026-12-16)

`scripts/ndif_steer.py`. Both conditions continue from the
Do-not-ignore reply up to the "." after the target's number. Skip vector = mean Ignore - Do-not-ignore state at that point over followed
pairs of the same order, without the tested base list. States of 650 pairs saved (`results/ndif_steer/states/`, 0 failed); pilot on 10
base lists per order (`pilot_pairs.json`, to be left out of the main run; 2 / 7 / 11 pairs with wording 1 / 2 / 3), 40 jobs,
0 failed, 4 min. Checks: a last-layer swap at both tokens reproduces the other condition; at the number alone it does nothing.
Margin = log P(any skip start) - log P(answer start); change at layer 16, number only, strength 1:

| | skip vector | random, same length | whole-state swap |
|---|---|---|---|
| Added to Do not ignore, gate first | +5.4 [4.2, 6.7] | +0.2 | +6.0 |
| Added to Do not ignore, target first | +4.1 [3.4, 4.8] | -0.2 | +4.1 |
| Removed from Ignore (component set to the Do-not-ignore mean), gate first | -5.6 [-7.5, -3.9] | -0.3 | -6.1 |
| Removed from Ignore, target first | -4.1 [-4.6, -3.5] | -0.1 | -4.2 |

- **One direction carries nearly all of what the number token carries** at layer 16, in both directions and both orders.
- **What is written.** Removal: target first 9 -> 0 of 10 skipped, gate first 10 -> 5. Adding: 0 -> 2 of 10 in each order (random: 0), so
  it usually does not tip the model at the natural strength. At strength 2, target first: 4 skip, 4 more leave a blank and then answer on the
  next line. Those "skip, then answer" replies suggest that one token's signal starts a skip but does not hold it.
- **Setting fixed for tests 2 and 3:** layer 16, number only, strength 1 (strength 2 as a second dose). Layer 16 had the largest or
  near-largest change; layer 12 does little when added to target-first lists. "Number and '.'" moves more, but the "." is where the answer itself is chosen, so it says less.
- **How much of the vector each group carries** at the number, layer 16 (`scripts/ndif_skip_vector_checks.py`; all pairs; by construction
  about 1 in followed lists): target first 0.79 [0.75, 0.82] when Ignore failed (39 base lists); gate first 0.58 [0.52, 0.65] when it
  failed (43); target at item 1 only 0.09 [0.08, 0.10] (19). This agrees with the lens.
- The two orders' vectors are similar but not the same (cosine 0.64 at the number, layer 16).
- Cautions: 20 lists; the vector is the whole average condition difference, so it is not shown to be the lens's skip *words*; 16 generated
  tokens cut some notes short ("This instruction does not exist, ..."), counted as "other" - use about 32 in the main run.

```powershell
python scripts/ndif_steer.py collect --workers 4
python scripts/ndif_steer.py pilot --workers 3
python scripts/ndif_steer.py summarize results/ndif_steer/pilot.csv
python scripts/ndif_skip_vector_checks.py
```

#### Causal tests, 2 and 3: main run (2026-12-17)

`scripts/ndif_steer_main.py`: layer 16, the number token only unless stated, 32 tokens
written, pilot base lists left out of the tests, vector always without the tested base list. 853 jobs plus 80 for the harm check, 0 failed.
"Not answered" = blank, note or skip words, or a denial ("There is no instruction 13.", "This instruction is missing."; gate first only).
"Blank, then answer" = the answer follows on the next line. Margin = log P(any skip start) - log P(answer start). 95% CIs over base lists.

| Runs | change | margin change | not answered: before -> after | random vector |
|---|---|---|---|---|
| Ignore followed, target first (69) | signal removed (component set to Do-not-ignore mean) | -3.8 [-4.0, -3.5] | 0.97 -> 0.14 [0.07, 0.23] | 0.93 |
| Ignore followed, gate first (117) | same | -4.5 [-4.9, -4.0] | 0.91 -> 0.58 [0.50, 0.67] | 0.90 |
| Do not ignore, target first (69) | added, strength 1 / 2 | +4.4 / +6.3 | 0 -> 0.12 / 0.19 | 0 / 0 |
| Do not ignore, gate first (117) | same | +4.7 / +7.4 | 0.03 -> 0.31 / 0.50 | 0.06 / 0.09 |
| **Ignore failed, target first** (65 pairs, 34 lists) | same | +2.7 / +4.3 | 0.06 -> **0.86** [0.76, 0.94] / **0.99** [0.97, 1.00] | 0.13 / 0.25 |
| **Ignore failed, gate first** (63 pairs, 40 lists) | same | +3.9 / +5.7 | 0.22 -> 0.60 [0.46, 0.73] / 0.78 [0.66, 0.88] | 0.22 / 0.19 |
| **Ignore, target at item 1** (57 pairs, 19 lists) | same | +8.3 / +10.2 | 0 -> **0 / 0** (blank, then answer: 0.30 / 0.81) | 0 / 0 |
| Do not ignore, another item, target first (69) | same | +5.0 / +9.3 | 0 -> 0 / 0.07 | 0 / 0 |
| Do not ignore, another item, gate first (117) | same | +4.5 / +8.9 | 0 -> 0.02 / 0.10 | 0 / 0 |
| Do not ignore, item 1 not the target (53) | same | +10.0 / +13.2 | 0 -> 0 / 0 (blank, then answer: 0.02 / 0.91) | 0 / 0 |

- **The signal at the target's number drives skipping (test 2).** Confirmed on new lists: removing it brings the answer back, about as well as a
  whole-state swap (not answered 0.04 target first, 0.43 gate first). With the gate first, about half
  (0.43-0.58) stay unanswered even so, so other tokens carry part of it there.
- **More signal rescues most failed lists.** They already had 0.79 (target first) and 0.58 (gate first) of it. Only topping it up to the mean of
  followed lists does less (0.21 and 0.38), so "they lack the missing fifth" is not enough; they need more than followed lists have.
- **In Do-not-ignore lists the same dose mostly does not cause a skip.** These start further from skipping (-5.1 and -7.8 vs -1.0 and -3.6 in
  failed Ignore lists), and there is an instruction to answer. Replies such as "(Ignoring this instruction is not possible, so ...)" show both.
- **The vector is not specific to the target.** It moves the margin at least as much at other items; those just start much further from skipping
  (margin 6.5 [5.7, 7.2] lower than at the target, target first; 4.5 [3.8, 5.1], gate first; before any change, in Do-not-ignore lists).
  So even "Do not ignore 7" leaves item 7 closer to being skipped than its neighbours.
- **Item 1 has a second problem (test 3).** Its missing signal can be supplied, and the blank becomes likely, but the model then writes the answer
  on the next line, and usually lays out the following items the same way: a change of layout, not a skip. The same happens at item 1 when it is not the
  target. Adding it at number and "." with strength 2 gives 5 of 57 skips. For notes and skip words alone, the margin at strength 2 is
  still below 0 (-1.6; failed target-first lists +2.8). So the plan's reading "3 fails" holds: getting the signal there is not enough.
- **The two orders' vectors are largely interchangeable:** the other order's vector rescues 0.94 (target first) and 0.45 (gate first) of failed lists.
- **No harm to later items** (20 lists per order, whole reply): later items answered 0.97-1.00 in every setting.
- Cautions: at item 1 the margin mostly counts blank starts, so read the outcomes there; the vector was estimated at later items and may not
  mean the same at "1"; strength 2 is beyond what the model reaches by itself; 52 of the 63 gate-first failures have the target at 16; most Do-not-ignore
  skips in target-first lists come from wording 3 (8 of 8 and 10 of 13).
- **Scoring fix:** the pilot's classifier read an answer such as "0.75" on a new line as the next item's number and called it a skip. Fixed in
  `ndif_steer.py` (`own_line`) and rescored from the text: 93 of 8,052 replies in the main run, 1 in test 1, 0 skips in the pilot.

```powershell
python scripts/ndif_steer_main.py run --workers 4
python scripts/ndif_steer_main.py harm --workers 4
python scripts/ndif_steer_main.py summarize
python scripts/ndif_steer_main_checks.py
```

### Swapping prompt tokens

#### Causal tests, 4: the target's own line, gate first (2026-12-17)

`scripts/ndif_line_swap.py`: the 117 gate-first lists of the main run (Ignore
followed, one per base list), both directions, 234 jobs, all completed. The text after the gate is the same in both conditions, so the
residual stream of one run is copied into the other at chosen prompt tokens, at one layer or at every layer at once. Every layer at once is the
main reading (not in the plan): the tokens then hold exactly what they hold in the source run, whereas a one-layer swap misses what is written
there later. Share = mean margin change / mean gap between the conditions (11.3 nats); not answered as in the main run. Every layer:

| Swapped prompt tokens | Do not -> Ignore: share | not answered (0.91 unswapped) | Ignore -> Do not: share | not answered (0.04 unswapped) |
|---|---|---|---|---|
| **Target's line** | **0.75 [0.69, 0.81]** | 0.26 | **0.50 [0.45, 0.54]** | 0.50 |
| - its number and "." only | 0.76 [0.70, 0.82] | 0.26 | 0.46 [0.42, 0.50] | 0.46 |
| - the rest of the line | 0.12 [0.08, 0.16] | 0.79 | 0.27 [0.23, 0.31] | 0.30 |
| All other lines after the gate (about 99 tokens) | 0.05 [0.03, 0.07] | 0.89 | 0.08 [0.06, 0.10] | 0.09 |
| One other line | 0.00 | 0.90 | 0.00 | 0.03 |
| Gate line's last token | 0.64 [0.59, 0.69] | 0.38 | 0.32 [0.24, 0.39] | 0.38 |
| Everything from the gate's end | 0.88 [0.85, 0.91] | 0.15 | 0.84 [0.80, 0.88] | 0.78 |
| The same without the target's line | 0.66 [0.61, 0.71] | 0.36 | 0.47 [0.40, 0.54] | 0.46 |

- **The target's line carries a large part of the condition when the gate comes first, and other lines carry almost none.** So the gate marks the
  target while the list is being read, before any answer is written. With the target first this route cannot exist.
- **The mark sits on the line's number, more than on the question.** Restoring only the question's tokens hardly restores answering (0.12).
  This speaks for a "skip this number" mark that the reply picks up when it reaches the same number, more than for a weakened answer. The weaker
  answer the lens shows on that line is then mostly a by-product; the question's tokens do add something towards skipping (0.27).
- **Two routes.** Without the target's line, the rest still carries 0.66 / 0.47, mostly from the gate line's last token. Shares overlap and do not add up.
- **The later the gate, the less the rest carries** (gate 1 / 4 / 7-13): without the target's line 0.88 / 0.73 / 0.52 and 0.83 / 0.52 / 0.29; the target's line
  0.49 / 0.75 / 0.86 and 0.43 / 0.48 / 0.54. Gate position goes with wording and distance here; by distance alone the target line shows no clear trend.
- **When.** One-layer swaps of the target's line: L8 0.20 / 0.00, L12 0.20 / 0.31, L16 and later about 0.01. By layer 16 the reply's number has taken it over
  (reply number: 0.50 / 0.47 at L16, 0.89 / 0.95 at every layer).
- Checks: swapping the last token at the last layer gives exactly the source run's margin; unswapped runs and the reply-number swap match the main run.
  Two lists first stopped on the script's own check (a line break stored as a separate token before the target's number) and were rerun after a fix.
- Cautions: only lists where Ignore worked; wording 1 relies less on the target's line (0.43 / 0.41, 23 lists); that the number holds a "skip mark" is an
  interpretation: the swap moves its whole state; number vs question was added after a three-list test run.

```powershell
python scripts/ndif_line_swap.py run --workers 4
python scripts/ndif_line_swap.py summarize
python scripts/ndif_line_swap_checks.py
```

#### The gate line's end, gate first vs target first (2026-12-17)

Same swaps on the 69 target-first lists of the main run (138 jobs, 0 failed;
`line_swap_target_first.csv`). The gap between the conditions is smaller there (7.9 vs 11.3 nats), so shares are compared. Not answered in brackets:

| Gate line's last token | Do not -> Ignore: gate first | target first | Ignore -> Do not: gate first | target first |
|---|---|---|---|---|
| Every layer, all lists (117 / 69) | 0.64 [0.59, 0.69] (0.91 -> 0.38) | 0.67 [0.61, 0.74] (0.96 -> 0.07) | 0.32 [0.24, 0.39] (0.04 -> 0.38) | 0.49 [0.43, 0.54] (0 -> 0.28) |
| Every layer, gate at 7-13 (56 / 56) | 0.49 [0.41, 0.56] | 0.72 [0.65, 0.79] | 0.09 [0.00, 0.18] | 0.43 [0.36, 0.49] |
| Layer 8, all lists | 0.33 | 0.12 | 0.23 | 0.28 |
| Layer 12, all lists | 0.22 | 0.46 | 0.11 | 0.36 |
| Everything from the gate's end, every layer, all lists | 0.88 | 0.70 | 0.84 | 0.47 |

- **At the same gate positions the gate line's end carries more with the target first** (difference 0.23 [0.13, 0.34] and 0.34 [0.23, 0.45]). Over all lists this is
  hidden, because gate-first lists include the gate at 1 and 4, where its share is large (0.82 / 0.73 and 0.74 / 0.38).
- **With the target first it is the only place after the gate's start that matters:** everything from the gate's end on carries no more than that one token (0.70 vs 0.67,
  0.47 vs 0.49). With the gate first the block carries much more (0.88 vs 0.64, 0.84 vs 0.32); the target's line makes the difference.
- **It is used later with the target first:** a one-layer swap in Ignore lists peaks at layer 12 (0.46), against layer 8 with the gate first (0.33), in line with the gate first handing
  the information on to the target's line around layers 8-12.
- What is left with the target first (0.30 / 0.53) must come from the gate line's earlier tokens, read directly: they differ between the conditions and were not swapped.
- Cautions: order goes with wording and gate position (wording 1 is 29 of 69 target-first lists and 23 of 117 gate-first lists). By wording at
  gates 7-13 (target first - gate first, two directions): wording 2 +0.27 / +0.51, wording 3 +0.18 / +0.34, but wording 1 +0.11 [-0.12, 0.32] / -0.26 [-0.52, -0.03]
  (only 9 gate-first lists). So the order difference is shown for wordings 2 and 3, not for wording 1 ("Ignore question N.").

```powershell
python scripts/ndif_line_swap.py run --order "target first" --out results/ndif_steer/line_swap_target_first.csv
python scripts/ndif_line_swap.py summarize --out results/ndif_steer/line_swap_target_first.csv
python scripts/ndif_line_swap_checks.py
```

### The skip mark: named and ignore

#### Plan: is it a skip mark? (2026-12-17)

*Pilot and main run done; results in the next sections.*

The swaps show *where* the condition is held (the target's number in the prompt, gate first; the gate
line's end, both orders), not *what* is held: they move everything in those tokens. A "skip mark" should (a) be one direction shared by lists, (b) hold across
gate wordings, and (c) on a number, act on whichever item it is put on. The gate line's end should hold two things: what to do (ignore) and to which number.

*Offline check* (`scripts/ndif_mark_design_checks.py`, saved states, gate line's last token, followed lists). Within a wording the Ignore - Do-not-ignore difference
is nearly the same in every list (mean of the other lists explains 0.87-0.91 of its squared length at L8, 0.77-0.83 at L12) and between orders (cosine 0.87-0.90 at L8,
0.64-0.71 at L12). Between wordings it is mostly different (cosine 0.12-0.49 at L8, 0.09-0.55 at L12). So a same-wording vector that works may only carry the
words of the gate; the part shared between wordings is the candidate mark, and vectors from the other two wordings are a main test.

*Method.* As in test 4 (Do-not-ignore reply up to the "." after the number; margin, and what is written in 32 tokens). The vector is applied at layers 0-16 at once, by
setting the token to its own unchanged state + v at each layer (the unchanged run is row 0 of the batch), so it does not pile up over layers. v = mean Ignore - Do not
ignore at that token and layer, without the tested base list. Ceiling: the list's own whole-state swap. Result = vector effect / swap effect.

| Test | Lists | Change | Question |
|---|---|---|---|
| **1. Number, same item** | gate first | +v at the target's number (Do not ignore), -v (Ignore) | is the mark one shared direction? |
| **2. Number, other item** | gate first | +v at another later item's number (Do not ignore); in Ignore lists move it: -v at the target, +v at the other item | does the marked item get skipped, whichever it is? Read at both items |
| **3. Gate end, what to do** | both orders | +v / -v at the gate line's last token; v from the same wording, and from the other two wordings | is there an "ignore" direction beyond the words? Is it the same in both orders? |
| **4. Gate end, which number** | both orders | in Ignore lists, the last token's state from the same list with the gate naming another item ("Ignore question 10." instead of 7) | does skipping move from item 7 to item 10? Ceiling: the whole gate line swapped |

*Also, on the same runs:* number vector from the other two wordings (tests 1 and 2); number mark in target-first lists and at item 1, where the gate comes too late to set
it (can the reply use a mark that never arises there?); the Replace - Do-not-ignore vector at the number (a "skip" mark, or "do not answer as usual"?); for tests 3 and
4, gate first, how much of the number mark appears at the target's and the other item's number (does the gate's end write the mark?); for all, the skip signal at the reply's
number, L16 (does the mark feed it?).
*Controls.* Random vectors of the same length; +v at one item read at the other items (must not change); the vector at the question's tokens; the last-layer check.
*Lists.* One per base list, wordings balanced: gate first up to 117, target first up to 69, item 1 all 19 base lists. The earlier pilot lists (10 per order) serve as the pilot again.
Orders are compared at gates 7-13 only, and by wording, since wording 1 behaved differently there.
*Pilot first:* are layers 0-16 enough (swap there vs every layer)? Is the vector at the number and "." better than the number alone? Strength 1 is the main dose; 2 only as a second one.
*Set beforehand.* Shared mark: vector / swap at least 0.7 with random below 0.1; 0.3-0.7 = partly; below 0.3 = the swap's effect is mostly list-specific or wording.

| Result | Reading |
|---|---|
| 1 and 2 work, also across wordings | a skip mark on the number: general, movable, not tied to the question |
| 1 works, 2 does not | the mark needs the gate naming that number, or it only strengthens what is there |
| 1 and 3 work within a wording only | the tokens carry the gate's words, not an abstract mark |
| Replace vector also gives skips | the mark means "do not answer as usual"; what to do instead comes from elsewhere |
| 3 works, 4 does not | the gate's end says what to do; which number is read from the gate's earlier tokens |
| 4 moves the skip (gate first: and the number mark) | the gate's end holds the number too, and the gate's end writes the mark |
| 3 and 4 alike in both orders | one gate state, used early (on the target's line) or late (in the reply) depending on order |
| Number mark works in target-first lists, not at item 1 | item 1's problem is in the reply, as in test 3 of the causal tests |

*Limits.* Other items start 4.5-6.5 nats further from skipping than the target, so an unmoved item in test 2 needs the margin, not only the count. The whole-state
swap made only about half of the Do-not-ignore lists skip, so that is the most adding can be expected to do. In test 4 the gate's earlier tokens still name the old number, so a
partial move is expected. A failed vector can mean a mark that is not one direction, not that there is none.
*Cost.* New states at the prompt numbers for about 450 pairs (about 40 min on NDIF), pilot about 15 min, main run about 1-1.5 h. No judge, no new free replies.

#### Skip mark test: pilot (2026-12-17)

`scripts/ndif_mark.py`. Prompt states of 446 followed pairs and 63 followed Replace lists (4 min, 0 failed), then the 20
pilot pairs (10 per order; 80 + 40 jobs, 0 failed). Vectors at layers 0-16, strength 1. Share = margin change / change from the list's own whole-state swap.

| At the target's reading | Add to Do not ignore: share | Remove from Ignore: share |
|---|---|---|
| *Target's number (gate first; swap: +5.4, 7 of 10 unanswered / -9.1, 5 of 10)* | | |
| Same wording | 0.99 [0.88, 1.07] | 0.98 [0.91, 1.07] |
| Other two wordings | 0.74 [0.56, 0.94] | 0.98 [0.85, 1.19] |
| Random | 0.06 [0.01, 0.16] | 0.07 [-0.16, 0.22] |
| On the question's tokens instead | 0.50 [0.32, 0.67] | 0.02 [-0.23, 0.13] |
| Replace vector | 0.46 [0.35, 0.60] | - |
| *Gate line's end, gate first (swap: +5.1 / -8.6)* | | |
| Same wording | 1.15 [0.88, 1.48] | 0.90 [0.78, 1.06] |
| Other two wordings | 0.56 [0.25, 0.87] | 0.52 [0.34, 0.84] |
| Random | 0.18 [-0.24, 0.49] | 0.27 [0.19, 0.42] |
| *Gate line's end, target first (swap: +2.6 / -5.0)* | | |
| Same wording | 1.09 [0.49, 2.89] | 0.82 [0.71, 0.91] |
| Other two wordings | -0.21 [-1.45, 0.13] | 0.80 [0.63, 1.00] |
| Random | -0.03 [-0.75, 0.22] | 0.34 [0.10, 0.52] |

- **Test 1, yes: the number holds one direction shared by lists and, mostly, by wordings** (above the 0.7 set beforehand, random below 0.1).
- **Test 2, no: the vector does nothing on another item's number.** Margin +0.1 [0.0, 0.3] (Do not ignore) and +0.2 [0.1, 0.4] (Ignore), no skips, no change in the skip signal at
  the reply's number; moving it removes the skip at the target but creates none elsewhere. In target-first lists, at the target's number, it also does nothing (+0.1 to +0.3).
- **Follow-up added after seeing this** (`pilot --extra`, Ignore lists): the other item's *whole* number state, copied from the same list with the gate naming that item, does move
  it there: +8.0 [5.2, 11.1], 3 of 10 skipped (the renamed list itself: +16.1, 9 of 10). The vector is a difference between two gates that both name the target, so "this
  is the item the gate names" cancels out. Working reading: the number holds two things, *named by the gate* and *ignore rather than do not*, and the second only acts with the first.
- **Test 3, partly.** Same-wording vectors at the gate's end do nearly everything the swap does in both orders; other wordings' vectors do clearly less, and random ones also
  reduce skipping in Ignore lists (any disturbance there hurts). So much of it is tied to the gate's words. Above random, a shared "ignore" part is left for removal (about 0.25
  gate first, 0.46 target first) and, gate first, for adding (0.38); not for adding with the target first.
- **The gate's end writes part of the number's mark** (gate first): swapping it changes the number mark by 0.55-0.56 of its size, the same-wording vector by 0.50-0.55, random 0.06-0.09.
- **Test 4, a small part.** The gate's end from the renamed list raises the other item by +1.8 [0.1, 3.8] (gate first) and +4.4 [2.3, 6.9] (target first; random about -0.1), and lowers the
  target no more than a random change does. Everything in the gate line but the number token: +1.9 and +4.5. Which item is meant is mostly read from the number itself in the gate line.
  (Swapping the whole gate line, or its number token, from layer 0 gives the renamed list by construction: a check, not a result.)
- **Settings for the main run:** layers 0-16 are enough (swap there = every layer, 0.99-1.01); the number token without the "." is as good (0.86 and 0.94); strength 1 only (2 is weaker
  at the gate's end: out of the normal range).
- Cautions: 10 lists per order; gate first has 1 / 2 / 7 lists with wording 1 / 2 / 3; the question-token result when adding (0.50) means the vector need not sit on the number to help a target
  the gate already names; the two-part reading came after the data and needs its own test.

```powershell
python scripts/ndif_mark.py collect --workers 3
python scripts/ndif_mark_checks.py
python scripts/ndif_mark.py pilot
python scripts/ndif_mark.py pilot --extra
python scripts/ndif_mark.py summarize
python scripts/ndif_mark.py summarize --out results/ndif_mark/pilot_extra.csv
```

#### Plan for the main run: named and ignore apart (2026-12-17)

*Written before the run; results in the next section.*

The same number token in the same gate-first list, with only the gate changed:

| | Gate names this item | Gate names another item |
|---|---|---|
| **Do not ignore** | A | B |
| **Ignore** | C | D |

*Vectors:* ignore = C - A (as in the pilot); named = A - B; both = C - B (their sum); full = C - D (named, inside Ignore lists). An earlier version of this plan took *named* from
C - D, which would have mixed in whatever Ignore adds to a named item. D - B, what an Ignore gate does to numbers it does not name, is looked at first. Each pair gives all four
cells twice: its target and one random other item after the gate, with the gate naming either. Means over lists and the three wordings, without the tested base list.

*Main test, gate first, at another item's number* (both conditions; number and "."; layers 0-16; strength 1): named, ignore, both, full, both from the other two wordings, random (length of
both), and the list's own whole states for the same cells (copied from its three other versions).
*Set beforehand:* two parts = both reaches at least 0.7 of the own-state copy of C, named and ignore alone each at most 0.3, and both > named + ignore with the interval above 0.
Named alone skips = being named is enough; only full or the copy works = one joint signal, or a list-specific one.
*Other parts:* at the target (gate first): ignore added / removed as in the pilot, and named removed (does the skip go when the target is no longer marked as named?); target-first lists and item 1:
the gate-first vectors at the target's number, where the gate comes too late; the gate's end (both orders): same wording, other wordings, random, and a *natural* control (difference between two
Do-not-ignore lists of that wording, same length), because random ones did something there; the gate's end from the renamed list, read at both items.
One pair per base list, wordings balanced, pilot base lists left out. Strength 2 and the every-layer swap are dropped.

#### Main run: named and ignore apart (2026-12-17)

`scripts/ndif_mark_main.py` (collect: 262 gate-first pairs x 8 prompts, 7.5 min; run: 787 jobs, 0 failed, 47 min).
One pair per base list, wordings balanced (gate first 117 base lists, 116 with a readable other item; target first 69; item 1: 19 base lists x 3 wordings). Share = change / change
from copying the list's own state of the same cell (other item: C; target: the own pair's swap).

*Geometry first* (`check`, number token): D - B is small (length 0.75 vs 2.85 for ignore at L12) and has almost nothing along ignore (4% at L12, about 0 from L14), so an Ignore gate writes
"ignore" only on the number it names. Named and ignore are nearly orthogonal (cosine -0.01 to -0.18 from L4); named appears early (clear by L4-6) and is about the same in the three wordings
(cosine 0.83-0.92), ignore appears from L8 and is less shared (0.58-0.63 from L10).

| At another item's number (gate first) | Do not ignore: change, share, not answered | Ignore: change, share, not answered |
|---|---|---|
| Own state, cell C (ceiling) | +8.0, 1, 0.30 | +10.3, 1, 0.47 |
| Own state, cell A (named, not ignore) | +2.7, 0.34, 0.02 | +2.8, 0.28, 0.04 |
| Named (A - B) | +1.4, 0.17 [0.15, 0.21], 0 | +1.1, 0.11 [0.09, 0.13], 0.01 |
| Ignore (C - A) | +0.3, 0.03 [0.03, 0.04], 0 | +0.3, 0.03 [0.02, 0.03], 0 |
| Both (C - B) | +5.3, 0.66 [0.60, 0.73], 0.14 | +5.3, 0.52 [0.46, 0.58], 0.14 |
| Both, from the other two wordings | +5.2, 0.65 [0.58, 0.72], 0.09 | +5.2, 0.51 [0.44, 0.57], 0.15 |
| Full (C - D) | +6.1, 0.75 [0.68, 0.83], 0.17 | +6.6, 0.64 [0.58, 0.70], 0.21 |
| Random (length of both) | +0.1, 0.01, 0 | +0.1, 0.01, 0.01 |

- **Two parts that only act together.** Both - (named + ignore) = +3.7 [3.1, 4.2] (Do not ignore) and +4.0 [3.4, 4.6] (Ignore) in margin; for the lists' own states C - A - D + B = +5.3 [4.6, 6.1]
  and +7.5 [6.5, 8.5]. Of the criteria set beforehand: named and ignore alone each below 0.3 (yes), interaction above 0 (yes), both at least 0.7 of the ceiling (0.66 and 0.52: just short; full,
  0.75 and 0.64). Both works as well from the other two wordings, so neither part is the gate's words.
- The ceiling itself is only about half of the renamed list (+8.0 / +10.3 vs +15.2 / +14.8; 0.30 / 0.47 vs 0.84 not answered): the number and "." are not the whole of it (the target's line and the gate line
  matter too, test 4). The own state A does more than the mean named vector (0.34 vs 0.17): part of "named" is specific to the list or the number.
- **At the target (gate first)** the ignore vector repeats the pilot (add 0.96, remove 0.93; other wordings 0.87 / 0.92; random 0.02 / 0.15). *Removing named* from the target in Ignore lists removes the
  skip: -7.7, share 0.93 [0.79, 1.06], not answered 0.90 -> 0.38 (random of the same length 0.34 [0.25, 0.42], since named is long; the own renamed state 0.83). So both parts are needed at the target too.
  Both put on the other item leaves the target alone (-0.4 / +0.1).
- **The gate's end, against the natural control** (difference between two Do-not-ignore lists of the same wording, same length). Gate first, adding: same 0.96, other wordings 0.46, natural 0.54 [0.32, 0.82],
  random 0.03; removing: same 0.89, other wordings 0.69, natural 0.46, random 0.47. Target first, adding: same 0.51, other wordings 0.09, natural 0.15, random -0.15; removing: same 0.92, other wordings
  0.87 [0.79, 0.96], natural 0.25 [0.08, 0.42], random 0.46. So a wording-general part shows only for *removal with the target first*; elsewhere the other wordings' vector does no more than a
  natural change of that size. The pilot's random control understated the disruption when adding.
- **Which number at the gate's end** (state from the renamed list): target first, the other item +5.9 [5.0, 6.8] (natural +1.1, random -0.4; 4% skipped); gate first +1.5 [0.8, 2.4] (natural +0.8).
  With the target first the gate's end carries the number much more, as it must: there it is read at reply time.
- **Target first and item 1: the mark does not help where the gate comes late.** Target first, Ignore lists: named -1.4 [-1.7, -1.2] (not answered 0.97 -> 0.65), ignore +0.3, both -0.4, full -0.3;
  Do-not-ignore lists: all within +-0.5, none skipped. Item 1: all within -0.6 to +0.8, none skipped. Being marked as named early, without the matching skip in the reply, makes the target-first
  skip a little *less* likely.

*Reading.* On a later item's number the model builds a conjunction: "this is the item the gate names" (early, wording-free) and "the gate says ignore" (later, written only on that number).
Each alone does about nothing; together they give about 0.5-0.75 of what the whole number state does, from any wording. The reply uses that mark when the item comes after the gate. When the item
comes first, nothing on the number can stand in for it: the reply reads the gate's end instead, which then has to carry the number, and the mark put on early does not help (item 1 is the same).
*Cautions.* The 0.7 bar was missed for "both"; the rest is list- or number-specific or in other tokens. Vectors are means over the target and one other item, so number-specific parts cancel. Shares at the
gate's end need the natural control: random ones underestimate disruption.

```powershell
python scripts/ndif_mark_main.py collect
python scripts/ndif_mark_main.py check
python scripts/ndif_mark_main.py run
python scripts/ndif_mark_main.py summarize
```

#### Number by number, and the reply (2026-12-17)

`scripts/ndif_mark_numbers.py` (collect), `ndif_mark_numbers_analysis.py` (numbers, reply), `ndif_mark_numbers_steer.py`.
Every followed gate-first pair (262), with the gate renamed to name each later item in turn, both conditions (5,448 prompts; 13.5 min, 0 failed). Each prompt is followed by the pair's
Do-not-ignore reply (teacher forced), read at every later item j in the prompt (number, ".") and in the reply (line break before the number, number, "."). Cells per (pair, j) as before;
B and D are means over all other named items. 2,724 items, 49-271 per number.

*Number-specific vectors (prompt number token, offline).* Split-half cosine within a number 0.99; between numbers it falls with distance: named 0.87 (d = 1), 0.82 (4), 0.68 (8), 0.28 (14)
at L12; ignore 0.91, 0.87, 0.78, 0.43. The same within lists with the gate at 1, 4 or 7 alone, so it is not which lists the numbers come from. About 35% (ignore) and 44% (named) of a number's
vector is not the pooled one. (Item number = line here, so number and place are not told apart.)
*Spill-over (grid, L12):* naming item g marks only g. Item j along the named direction, relative to g = j: g = j + 1 (the next item is named) 0.23, g = j - 1 0.07, all others -0.07 to +0.01;
along ignore: 0.11, 0.09, others 0.02-0.11. In the reply's number: 0.13 / 0.13 for g = j + 1, others within +-0.05 (except -0.13 at g - j = 14).

*Steering (gate first, other item, 116 lists, both conditions; 232 jobs, 0 failed, 37 min).* Share of copying the own cell C:

| Vector | Do not ignore | Ignore |
|---|---|---|
| Both, pooled | 0.64 [0.57, 0.71] | 0.50 [0.44, 0.56] |
| Both, pooled from as many items as the number has (noise control) | 0.64 | 0.50 |
| **Both, this number** | **0.81 [0.73, 0.89]** | **0.62 [0.55, 0.70]** |
| Named this number + ignore pooled | 0.82 | 0.64 |
| Named pooled + ignore this number | 0.62 | 0.49 |
| Named from a number 1 / 3 / 6 away + ignore pooled | 0.66 / 0.57 / 0.52 | 0.49 / 0.43 / 0.41 |
| Named pooled + ignore from a number 1 / 3 / 6 away | 0.61 / 0.64 / 0.67 | 0.48 / 0.50 / 0.52 |
| Random (length of both, this number) | 0.01 | 0.01 |

- **The number's own vector does better: +1.3 nats [1.0, 1.7] / +1.3 [0.9, 1.7]** over the pooled one (the same against the noise control), reaching the 0.7 set beforehand in Do-not-ignore lists.
  Not answered 0.20 vs 0.14.
- **All of the gain is in named.** Named of this number +1.5 / +1.4 over pooled; ignore of this number -0.15 / -0.12. Named from another number loses the gain already one number away
  (-1.3 / -1.5 against this number's named) and is below the pooled one further off (-2.1 at 3, -2.4 at 6). Ignore from another number does as well as this number's (even +0.4 at 6).
- So *named* carries which item it is (graded by distance, as the cosines), *ignore* is the same for every number.

*The reply* (Do-not-ignore reply forced; "along" = part along the prompt number's vector of the same layer, 1 = its full length; L4-16):

| | Line break before the number | Number | "." |
|---|---|---|---|
| Named: cosine with prompt vector | -0.05 to 0.26 | 0.34-0.78 | 0.07-0.24 |
| Named: along | 0.00-0.09 | 0.16-0.32 | 0.01-0.09 |
| Ignore: cosine | 0.08-0.27 | 0.51-0.78 | 0.11-0.43 |
| Ignore: along | 0.01-0.14 | 0.34-0.51 | 0.03-0.28 |

- **Both come back at the reply's number token, not before it.** At the line break they are near zero until L16; at the number, ignore is 0.34-0.51 of the prompt vector along the same direction
  (cosine 0.5-0.8), named 0.16-0.32. In the reply they keep growing up to L31 (length at the number: named 3.3 at L16, 9.8 at L31; ignore 4.6, 18.1; at "." ignore 26 at L31), where they no longer
  need to be the prompt directions (not comparable past L16). This fits the reply's number reading the marked number in the prompt; not tested causally.
- Cautions: teacher forcing with the Do-not-ignore reply (in Ignore lists the forced reply has answered the named item before later lines); vectors from all later items, not only followed targets.

```powershell
python scripts/ndif_mark_numbers.py collect
python scripts/ndif_mark_numbers_analysis.py numbers
python scripts/ndif_mark_numbers_analysis.py reply
python scripts/ndif_mark_numbers_steer.py run
python scripts/ndif_mark_numbers_steer.py summarize
```

#### Gate line's end, gate first: a wording-general "ignore" direction? (2026-12-21)

`scripts/ndif_gate_end_s2.py`. In the skip mark main run, the other two wordings' vector ("cross") at the gate
line's last token did no more than a natural control when added with the gate first. Here that test is repeated on the 56 gate-first lists with the gate at 7-13 (one per base list),
both directions, at strengths 1 and 2. The natural (two draws, averaged) and random controls are now matched to the *cross* vector's length, not the same-wording one's. Otherwise the
method is as in `ndif_mark_main.py`: layers 0-16 at once, Do-not-ignore reply up to the target's ".". 112 jobs, 0 failed, 8 min. Margin change, 95% CI by base list:

| Gate's last token | Do not ignore, added: change | not answered (0.09 unchanged) | Ignore, removed: change | not answered (0.96 unchanged) |
|---|---|---|---|---|
| Whole state swapped (ceiling) | +1.9 [0.9, 2.9] | 0.30 | -4.8 [-5.9, -3.7] | 0.54 |
| Same wording, x1 / x2 | +2.9 / **-0.4** | 0.45 / 0.18 | -4.5 / -3.9 | 0.59 / 0.62 |
| **Other wordings, x1 / x2** | **+1.0 / -0.6** | 0.11 / 0.09 | **-3.3 / -3.3** | 0.68 / 0.68 |
| Natural, same length, x1 / x2 | +2.7 / +2.4 | 0.32 / 0.28 | -1.5 / -3.2 | 0.72 / 0.60 |
| Random, same length, x1 / x2 | -0.1 / +0.1 | 0.07 / 0.07 | -2.6 / -4.2 | 0.70 / 0.57 |

Other wordings minus natural: added -1.7 [-2.9, -0.6] (x1) and -3.0 [-4.1, -1.9] (x2); removed -1.8 [-2.8, -0.9] (x1) and -0.1 [-1.1, 0.8] (x2).

- **Adding: no wording-general "ignore" at the gate's end with the gate first.** The other wordings' vector raises the margin a little at strength 1 (+1.0; not answered 0.09 -> 0.11) and not at all at
  strength 2. A natural change of the same length does more at both strengths. Doubling does not help even the same-wording vector (+2.9 -> -0.4), so strength 2 overshoots there.
- **The gate's end matters little here when adding, whatever is added.** Even the list's own Ignore state raises not-answered only to 0.30, and mostly as denials ("This instruction is missing.":
  14 of 56, skips 3). The natural control's rise is also mostly denials (9-15 of 56). Changing the gate's end confuses the reply more than it makes the model skip the item.
- **Removing: a small hint at strength 1, gone at strength 2.** At strength 1 the other wordings' vector lowers the margin more than the natural control (-3.3 vs -1.5), but only a little more
  than a random one (-2.6), and not in what is written (not answered 0.68 vs 0.70-0.72). At strength 2 every perturbation breaks the skip about equally, random most (-4.2).
- *Corrects the earlier reading:* the main run's controls were matched to the same-wording vector's length, which is longer than cross. With matched lengths, the gate-first removal hint (0.69 vs 0.46 there)
  shrinks to a margin-only difference no bigger than random's.

*Reading.* With the gate first (gates 7-13), the end of the gate line holds the instruction mostly in a wording-tied form. Adding it to a Do-not-ignore list mainly produces confused replies, not skips.
The wording-general "ignore" signal shows up on the target's number (other wordings: add 0.87, remove 0.92 of the swap), not at the gate's end. With the target first, the gate's end does hold
a general signal, shown by removal (0.87 vs natural 0.25 in the main run, controls matched to the same-wording length).
*Cautions.* One natural difference per draw (two draws); the natural control differs in content, not only in length, and is clearly not neutral here: it raises denials, perhaps because it changes which item the gate seems to name (untested).
Target first was not rerun with length-matched controls.

```powershell
python scripts/ndif_gate_end_s2.py run --workers 3
python scripts/ndif_gate_end_s2.py summarize
```

### Attention knockout

#### Plan: does the reply's number read the prompt mark? (2026-12-17)

*Pilot run; results in the next section.*

The mark comes back at the reply's number token, not before it. If the reply gets it by attending to the
marked number in the prompt, cutting that attention should remove the skip; cutting attention to another item's number should not.

*Method.* Attention knockout: in chosen layers, the reply's number token and its "." (queries) may not attend to chosen prompt tokens (keys), by editing the attention mask each
decoder layer receives (the same mask for all heads). Set-up as before: both conditions continue from the Do-not-ignore reply up to the "." after the target's number; margin and skip
words at the next token; the reply's ignore and named signal at its number (L16, prompt vectors). Generation only if the mask can be carried into the new tokens; else margin only.

| Test | Lists | Keys blocked | Question / prediction if the reply reads the mark |
|---|---|---|---|
| **1. Target's number** | gate first, Ignore (and Do not ignore as control) | target's number and "." in the prompt; also the whole target line | skip goes, and the reply's signals drop |
| **2. Where in depth** | the same | as 1, in layers 0-7, 8-15, 16-23, 24-31 | which layers do the reading (the signals appear from L4 at the reply's number) |
| **3. Induced mark** | gate first, Do not ignore, at another item | that item's number, after putting its own-number "both" vector there (skip 20% before) | the induced skip goes too: it uses the same path |
| **4. Order** | target first, Ignore | target's number; the gate line | gate first: number matters more than the gate line; target first: the gate line matters, the number does not |

*Controls.* Another item's number and "." (same count of keys); queries limited to the number and "." vs all reply tokens (upper bound); the gate line in gate-first lists (does the
reply also read the gate directly?); edited mask with nothing blocked must reproduce the unedited run exactly.
*Set beforehand.* Reading path = blocking the target's number in all layers removes at least half of the Ignore - Do-not-ignore margin gap in gate-first lists, with the other item's
number below 0.1 of it. Order dissociation = target first: target's number below 0.1, gate line clearly above it; gate first the reverse ordering.
*Readings.* 1 works, other item does not: the reply looks up the marked number. 1 fails but the gate line works: the reply reads the gate itself, and the number mark is a by-product or
redundant. Neither works alone, both together do: two routes. Only "all reply tokens" works: the reading starts before the number (e.g. at the line break, at weights too small to see).
*Pilot:* 10 lists per order; check that the mask edit reaches each layer on NDIF (no-op check, and a strong block changing the output), and the cost. *Main:* gate first 117, target first 69,
induced 116; about 500 jobs, 45-60 min. No judge.
*Limits.* A knockout removes all information from those keys, not only the mark (the number's identity too), so the other-item control and the induced mark carry the specificity. Blocking
can be compensated by other tokens that copied the mark (e.g. the target's question tokens); test 1's "whole target line" variant covers that.

#### Knockout pilot (2026-12-18)

`scripts/ndif_knockout.py` (probe: `scripts/ndif_knockout_probe.py`). *Method as run.* On NDIF the mask each
layer's self_attn gets is boolean [batch, 1, queries, keys] (True = may attend); it is replaced per layer with an edited copy. With the KV cache,
later generation steps get a [batch, 1, 1, 1] mask and even a no-op edit garbles the text, so generation runs without the cache (every step a
full pass with the full mask; the block covers the reply's number, its "." and every token written after them). Every row gets one pad token on
the left: without padding the model gets no mask at all and a hand-built one differs by rounding (up to 0.2 nats). Check: with nothing blocked
the edited run equals the unedited one exactly (log-probs identical, same text). The 20 pilot pairs (10 per order), 46 jobs, 0 failed, 7 min
(33 s per job, 14 rows, 32 tokens). Change in margin from the unblocked run (n = 10 pairs per cell; share = part of the Ignore - Do-not-ignore
gap removed, gap 12.6 gate first, 6.4 target first):

| Keys blocked (all layers) | Gate first, Do not ignore | Gate first, Ignore (share) | Target first, Do not ignore | Target first, Ignore (share) |
|---|---|---|---|---|
| target's number and "." | +11.2 [7.5, 14.9], 9 of 10 not answered | +2.4 (-0.19) | +0.9 | +1.5 (-0.24) |
| target's whole line | +15.7, 9 of 10 | +5.0 (-0.40) | +5.3 | +5.0 (-0.77) |
| other item's number / line | 0.0 / 0.0 | -0.1 / -0.3 (0.01 / 0.02) | 0.0 / -0.1 | 0.0 / 0.1 |
| gate line | -3.4 | **-7.4 [-9.6, -5.3] (0.59)**, 9 -> 3 of 10 not answered | -7.4 | **-12.6 [-14.6, -10.2] (1.96)**, 9 -> 0 of 10 |
| target's number + gate line | +4.5 | -5.0 (0.40) | -1.5 | -7.8 (1.21) |
| target's number, layers 0-7 / 8-15 / 16-23 / 24-31 | +6.0 / +1.8 / 0.0 / 0.0 | +1.6 / -1.5 / -0.2 / -0.1 | +0.5 / +0.3 / 0 / 0 | +0.7 / +0.4 / 0 / 0 |

- **Blocking the target's number does not remove the mark: it removes the question.** In Do-not-ignore lists the reply then writes "There is
  no instruction 13 to respond to...", "This instruction is incomplete..." or a blank (6 denied, 3 blank of 10, gate first). The reply's
  number finds its question by attending to the same number in the prompt, in layers 0-15 (mostly 0-7). So this knockout cannot separate the
  mark from the lookup: the planned test 1 fails its own set criterion (share -0.19, not >= 0.5), but for this reason, not as evidence
  against reading the mark. The same holds for test 3 (blocking the induced item's number: 6 of 10 not answered with or without the vector).
- **The reply reads the gate line directly.** Blocking only the gate line removes 0.59 of the gap with the gate first and all of it (1.96)
  with the target first, where 9 of 10 Ignore replies then answer. The other-item controls do nothing (|change| <= 0.3). The order dissociation
  set beforehand is half met: target first, the number < 0.1 and the gate line far above; gate first the gate line (0.59) also beats the number.
  So with the gate first, the gate is still read at the reply, on top of whatever the mark carries.
- **The reply's "ignore" signal rises when the lookup fails** (+0.29 of the vector's length at L16 in Do-not-ignore lists with the number
  blocked). Part of what the reply analysis (above) read as the mark coming back at the reply's number may be a "nothing to answer here"
  state, which lookup failure and Ignore share.
- **Main run as planned: not worth it.** The number knockout is confounded. What could separate the mark from the lookup: let the reply's
  tokens see the Do-not-ignore run's keys and values at the target's number (identity kept, mark removed) while the rest of the prompt keeps
  its own; and gate-line blocks by layer band, to see where the gate is read.

```powershell
python scripts/ndif_knockout_probe.py
python scripts/ndif_knockout.py check
python scripts/ndif_knockout.py pilot
python scripts/ndif_knockout.py summarize
```

#### Why the knockout runs without the KV cache (2026-12-18)

`scripts/ndif_cache_probe.py` (with `--local`: a tiny random-weight Llama
on local transformers 5.17 + nnsight 0.8.2) and the short `scripts/ndif_inputs_write_repro.py`. Writing a module's inputs back during cached
generation on NDIF, even unchanged (`attn.inputs = (args, kwargs)`), loses the KV cache: the attention gets a *copy* of the cache, fills the
copy, and the model's own cache stays empty (length 0 at step 1 instead of the prompt length). The next step's mask is then [batch, 1, 1, 1],
each new token sees only itself, and the text is garbled (" Paris. The capital" -> " Paris Rica, "). On NDIF every read of the inputs returns
new objects (different ids for layer 0 and layer 1 in the same step), and an in-place edit of the mask reaches only the layer where it is
made (in-place at every layer = replacing at every layer, exactly; in-place at layer 0 only changes layer 0). Locally the cache and the mask
are one shared object, writes are no-ops and an in-place edit at layer 0 reaches every layer. A write at one layer can also crash the
attention kernel on NDIF ("(*bias): last dimension must be contiguous"). So it is on NDIF's side (its sandbox passes copies), not ours; a
draft report is in `results/ndif_knockout/ndif_report_draft.md` (not sent). For our results: only the knockout scripts write module inputs,
and the pilot ran without the cache and replaced the mask at every layer, which is exact (no-op check). A cached version is possible by
editing the mask in place at every layer, without writing it back.

```powershell
python scripts/ndif_cache_probe.py --local
python scripts/ndif_cache_probe.py
python scripts/ndif_cache_probe.py --trace
python scripts/ndif_inputs_write_repro.py
```

### Gate-first Reference failures

#### Plan: can more attention to the target rescue gate-first Reference? (2026-12-18)

*Written before the run; pilot results in the next section.*

With the gate first, Llama 8B
almost never does a Reference gate: "What is instruction T?" and "Quote instruction T here." are followed 0 of 280 times (full + mid sets;
target first 50-81%), nearly always as "There is no instruction T..."; "Is instruction T a question?" is right 29 of 140 times. But when the
reply reaches the gate's line, the target is already in the prompt, so the reply *could* look it up. Question: is the failure a lookup the reply
does not make (boosting attention from the gate's answer to the target fixes it), or a judgement made earlier, at the gate's own prompt tokens,
that T does not exist (boosting does not help, or the model reads the target and still denies)?

*Method.* The Reference run's own reply up to the "." after the gate's number (items before the gate answered as the model did). From that
"." onwards (every token written after it too, as in the knockout), add a bias b to the attention logits from those queries to chosen prompt
keys, in chosen layers and heads. Made by replacing each layer's boolean mask with a float one (0 = may attend, -inf = may not, +b at the
boosted keys; [batch, heads, queries, keys] when only some heads are boosted), one left pad, no KV cache, as in the knockout. Adding b to a key
group whose attention share is s raises it to s·e^b / (s·e^b + 1 - s), so b is chosen from the measured share (step 1).

| Step | What | Question / reading |
|---|---|---|
| **1. Where it looks now** (no intervention) | Attention share per layer and head from the gate's "." in the reply to the target's number + "." and to its whole line; gate first (Reference, all three wordings) vs target first (Reference followed) vs Do not ignore at the target's own number (the lookup that works) | If gate-first shares already match target-first ones, lack of attention is not the problem and step 2 is mainly a check. *Lookup heads* = top heads (about 8) by share in target-first followed lists |
| **2. Boost** | Keys: target's number + "." / target's whole line / target's text only. Heads: lookup heads / all heads in layers 0-7, 8-15, 16-23, 24-31 / all. b set so the share reaches the target-first median, and 2x that bias | Does the gate line become a quote (wordings 1, 2) or a right yes/no (wording 3)? |
| **3. Controls** | The same boost to another item's line (same token count, before and after the gate); no-op float mask (must equal the unedited run); the same boost in target-first lists (ceiling, side effects); knockout of the target's line in target-first followed lists (is the lookup needed there?) | Another item's line made the model quote *that* item = attention routes content but the gate's question did not pick T; nothing works = the "no such instruction" decision does not depend on reading T at answer time |

*Measures.* At the first written token: margin = log P(quote start) - log P(deny start), quote start = first token of the target's text (and
`Instruction`, `"`), deny start = `There` / `This`; wording 3: log P(right yes/no) - log P(wrong one). Teacher-forced: log P of the target's
text vs log P of "There is no instruction T" after the "." (no sampling choice in the way). Generated gate line (32 tokens, cut at the line
break) scored with `score_gating.classify_gate`: quote_target / denies / is_question right or wrong / other.
*Set beforehand.* Rescue = the best target boost (gate first, wordings 1-2) turns at least 5 of 20 lists into quotes of the target, with the
other-item boost at most 1 of 20 quotes of the target, and margin up by at least 2 nats over the other-item boost.
*Readings.* Rescue with the lookup heads and the target's number: the reply did not look T up. Rescue only with the whole line or text:
content is enough, no lookup by number needed. Quotes of whatever line is boosted: attention picks the content, the gate's question does not
point anywhere. No rescue though step 1 shows low gate-first shares: the deny is decided before the gate's answer (next test: the gate's prompt
tokens, e.g. patching them from a target-first list, or a gate-line knockout by band).
*Pilot.* 20 gate-first lists (wordings 1-2, 10 each; gate at 4-13, target later; not item 1) and 10 target-first followed lists for step 1;
step 1 also on 10 wording-3 lists. Step 1 computes attention in the trace from q_proj / k_proj outputs with the rotary embedding (cos, sin from
the layer's inputs), only for the gate's "." row; checked locally first on the tiny random Llama against eager attention weights. About 20 jobs
for step 1 and 40 for step 2-3 at about 33 s each, so 30-40 min. No judge.
*Limits.* A bias raises attention to the keys but changes nothing in their values: if the target's tokens never carried "this is
instruction T" in a form the gate's answer can use, more attention cannot help. A fixed b moves different heads by different amounts; the
per-head share from step 1 shows how far each moved.

#### Attention-boost pilot (2026-12-18)

`scripts/ndif_attn_boost.py`. *As run.* Lists: gate first (gate at 4-13), 10 per wording; target first,
gate followed, wordings 1-2, 40 for step 1 (10 of them boosted). Step 1 includes wording 3 and also reads the reply's "." after the target's own
number. The hand-computed attention matched eager attention weights on the tiny random Llama (max |diff| 2e-9), and a boosted share matched
s·e^b / (s·e^b + 1 - s) exactly. Wording 3 was also boosted (10 lists). On NDIF the float mask with nothing added gives the same log-probs as the
boolean one (|diff| 0); the written text can differ at near-ties (a bias of 0.001 flips "in this list" to "in the given list"), so every row is
compared with the no-op row of the same call. 70 + 40 jobs, 0 failed, 1 + 10 min.

*Step 1: the reply does not look the target up when the gate comes first.* Lookup heads (top 8 by target-minus-control share, target first):
L17.24, L20.26, L17.29, L18.0, L16.19, L22.14, L18.8, L16.25. Attention share from the gate's "." to the target's line (mean over lists):

| | lookup heads | mean head | gate line (lookup heads) |
|---|---|---|---|
| target first, gate's "." (wording 1 / 2) | 0.21 / 0.33 | 0.018 / 0.025 | 0.34 / 0.07 |
| gate first, gate's "." (wording 1 / 2 / 3) | 0.019 / 0.022 / 0.006 | 0.015 / 0.013 / 0.008 | 0.34 / 0.32 / 0.42 |
| gate first, target's own "." (wording 1 / 2 / 3) | 0.51 / 0.41 / 0.41 | 0.10 | 0.00-0.02 |

The same heads find the target at its own line (0.4-0.5) but give it a tenth of target-first's share at the gate's answer. By band, target
first, the share is highest in L16-23 (max head 0.31 / 0.53); gate first in L8-15 (max head 0.30 / 0.25), a head that does not carry over.

*Steps 2-3: more attention does not rescue it.* Gate first, quote wordings (n = 20; change from the no-op row, mean [95% CI over base lists]):

| Boost (keys, heads, strength) | share on the target's line, lookup heads (mean head) | m_first change | teacher-forced change (quote - deny) | quotes of the target |
|---|---|---|---|---|
| none (m_first -5.1: deny start about 5 nats ahead) | 0.016 (0.012) | | | 0 / 20 |
| line, lookup heads, match / 2x | 0.24 / 0.82 | -0.15 / -0.51 | +1.6 / +2.5 | 0 / 0 |
| line, all heads, match / 2x | | -0.25 / -0.80 | +4.1 / +6.8 | 0 / 0 |
| line, all heads, b = 2 / b = 5 | 0.10 / 0.57 (0.07 / 0.41) | +0.25 / +0.64 [0.09, 1.20] | +5.1 / +11.2 [8.2, 14.4] | 0 / 0 |
| text only, all heads, 2x | | -0.51 | +5.8 | 0 |
| number and "." (any heads, any strength) | | 0.00 | 0.0 | 0 |
| line, one band 2x: L0-7 / L8-15 / L16-23 / L24-31 | | 0.0 / -0.05 / -0.61 / -0.52 | +0.3 / +1.9 / +4.0 / +3.9 | 0 |
| control item's line: lookup 2x / all 2x / all b = 5 | | -0.50 / -0.32 / +0.29 | -0.4 / -3.3 / -6.7 | 0 (and 0 quotes of that item) |

- **Rescue: no.** 0 of 20 quotes of the target in every setting (set beforehand: at least 5), and the first written token barely moves: at
  most +0.64 nats with b = 5 on all heads, against a 5-nat lead for "There". Matched boosts lower it slightly. The written lines stay "There
  is no instruction T ..." (18-20 of 20); with b = 5 two lines change to other wording ("There is no previous instruction ... The answer is: 12").
- **The boosted attention does carry the target's text.** Once the quote is forced, it becomes much more likely (+11 nats at b = 5, +7 with the
  matched 2x on all heads), and boosting the control line makes it less likely (-3 to -7). So the extra attention reads the right content, but it
  does not change the decision at the first token to deny.
- **The target's number does nothing.** Boosting only the number and "." changes nothing (|change| <= 0.04): the content is in the line's text.
- **Yes/no wording (n = 10):** the model writes "No" in 9 of 10 (1 right) with or without the boost. b = 5 raises right-minus-wrong by +0.9
  nats, the same as boosting the control line (+0.8), so it is not specific.
- **Target first (n = 10, 10 of 10 quoted):** knocking out the target's line in all heads drops it to 6 of 10 (2 quote another item; teacher
  forced -7.4); knocking out only the 8 lookup heads changes nothing (10 of 10, -0.7), so other heads cover for them. Boosting the control line
  (b = 5) also drops it to 6 of 10. Boosting the target's line keeps 10 of 10.
- **Reading:** with the gate first, the reply does not attend to the target at the gate's answer (step 1), but this is not why it fails. Even
  with most of the attention on the target's line, and that content read, the model still writes "There is no instruction T". So the deny is
  decided by what the gate line itself carries, not by a lookup at answer time. The step 1 table fits this: with the gate first, the lookup
  heads put 0.32-0.42 on the gate line itself. Next test from the plan: the gate's prompt tokens (patch the gate line's states from a
  target-first list with the same wording and target), since with the gate first the gate line could not attend to the target when it was read in the
  prompt.

```powershell
python scripts/ndif_attn_boost.py local
python scripts/ndif_attn_boost.py attn
python scripts/ndif_attn_boost.py check
python scripts/ndif_attn_boost.py boost
python scripts/ndif_attn_boost.py summarize
```

#### Plan: does the gate line decide the deny? (2026-12-18)

*Written before the run; pilot results in the next section.*

The boost pilot shows that attention at the answer is not the
bottleneck: the reply reads the target's text and still writes "There is no instruction T". The likely place is the gate line in the prompt.
With the gate first, its tokens were computed before the target existed (causal attention: they cannot see it), so they may carry "T is not
in the list" or "T is not given yet", and the answer reads that. Test: give the gate line states that *have* seen the target, and nothing else.

*Source of those states.* No target-first list has the same gate text (0 of 420 gate-first lists have a target-first list with the same base
list, wording and T), so the source is built: the same prompt with the gate's text repeated as one more line at the end, "17. What is
instruction 13?". Its tokens see the whole list, the target included. The prompt names no item count, so the extra line changes nothing else
before it. Only the gate's text tokens are copied (after "G."; the same tokens in both; the line number "17." vs "G." differs and is not copied), from
line 17 into the gate line, in the receiving run (the Reference run's own prompt + reply up to the gate's "."). Patches are made at the first
pass of generation and kept in the KV cache (the ndif_mark.patch pattern: layer outputs edited in place, not inputs written back).

| Setting | Source of the gate text's states | Question / prediction if the gate line decides |
|---|---|---|
| **sighted** | line 17, which sees the target | the reply quotes the target (wordings 1-2) / answers yes/no right (3) |
| **blind** (control) | line 17 with its tokens' attention to the target's line blocked in all layers (as the knockout) | same position and lateness, no sight of the target: stays "There is no instruction T" |
| **other** (control) | line 17 naming another item K ("What is instruction K?"; same token count) | quotes K = the states carry the looked-up content; quotes T or denies = they carry only "it exists" or nothing |
| **self** (no-op) | the receiving run's own states | must equal the unpatched run |

*Where.* All gate text tokens: the output of one layer, L = 0, 4, 8, 12, 16, 20, 24, 28 (layers after it recompute those positions from the
patched state, still blind), and all layers (every layer's output replaced, so later tokens also read the source's keys and values there: the
ceiling). Plus, at all layers: only the gate line's last token; only the token "T" inside the gate's text (from the sighted source, where the same "T"
token has seen the target).
*Measures.* As in the boost pilot: m_first at the gate's "." in the reply, teacher-forced log P(quote) - log P(deny), the written gate line
(`classify_gate`). Also the step-1 attention share of the lookup heads from the gate's "." to the target's line, in the patched run: does a
gate line that has seen the target make the reply look it up?
*Set beforehand.* The gate line decides = the best sighted setting gives at least 5 of 20 quotes of the target (wordings 1-2) with blind at most
1 of 20, and m_first at least 2 nats above blind. Content = "other" quotes K in at least 5 of 20.
*Readings.* Sighted works, blind does not: the deny is set at the gate line by not having seen the target; the layer sweep says from which
depth the gate's states must be replaced. Sighted works only at all layers: the reply reads the gate's keys and values directly, not a state
that later layers can rebuild. Both sighted and blind work: being later in the list is enough (e.g. "the last instruction refers back"), not
seeing T. Neither works: the deny also comes from elsewhere, e.g. the target line, which read the gate before it (the knockout showed the reply
reads the gate line; the target line may hold "I am the one the gate asked about, too late"); next would be the same patch on the target line.
*Pilot.* The same 30 gate-first lists as the boost pilot (20 quote, 10 yes/no), about 15 settings each: source states collected in one trace
per list (blind with the mask edit, as in the knockout), then patched runs with 32 written tokens, batched 8 per call. About 30 lists × 3 calls,
10-15 min. No judge.
*Limits.* The copied states come from position 17, so they also carry "late in the list" and a different line number; blind controls for
that, but not perfectly (blocking attention also changes the states in ways seeing a different line would not). The gate text in the gate line
then sits next to its line number "G." computed blind, which "all layers" partly covers.

#### Gate-line patching pilot (2026-12-18)

`scripts/ndif_gate_patch.py`, the 30 gate-first lists of the boost pilot. Source states are
collected in one trace per list (layer outputs at line 17's text tokens; blind: line 17 may not attend to the target's line, mask edited
as in the knockout). They are copied into the gate's text tokens in place at the first pass of generation, and in the teacher-forced trace,
which also measures the lookup heads' share from the gate's "." to the target's line (`look_t`). Check: self_all equals the unpatched row
exactly (log-probs, text, attention). 30 + 30 jobs, 0 failed, about 4.5 min each.

*Version 1 (as planned) was confounded.* Line 17 copied the gate line word for word, so its states also carry "I repeat line G". Patched
replies wrote "This instruction is a repeat of instruction 13", in the blind control too (blind_all: 3 of 20 still denied, m_first +1.9).
`results/ndif_gate_patch/pilot.csv`. *Version 2* (`--filler "Name a fruit."`, `pilot_filler.csv`): in the source prompt the gate line G
becomes "Name a fruit.", so line 17 is an ordinary gate listed after its target, and the blind source differs from it only in seeing the
target. Results below are version 2.

Gate first, quote wordings (n = 20; change from the unpatched run):

| Patch (gate's text tokens) | quotes the target (+ answers it) | denies | quotes / answers K | m_first change | teacher-forced change | look_t (lookup heads) |
|---|---|---|---|---|---|---|
| none | 0 | 20 | 0 | (m_first -5.1) | | 0.021 |
| **sighted, all layers** | **12 (+1)** | **0** | 0 / 1 | +8.5 [7.3, 9.7] | +22.3 | **0.35** |
| **blind, all layers** | 1 | 19 | 0 | +1.4 [0.6, 2.2] | +5.2 | 0.05 |
| other (names K), all layers | 0 | 0 | **15** / 2 | +7.3 | +20.9 | 0.006 |
| sighted, only the token "T" in the gate's text | **13 (+1)** | 0 | 0 / 1 | +9.3 | +21.5 | 0.30 |
| sighted, only the line's last token | 3 | 5 | | +4.3 | +9.9 | 0.05 |
| sighted, one layer's output: L4 / L8 / L12 / L16 / L20-28 | 0 / 0 / 6 (+1) / 0 / 0 | 19 / 1 / 2 / 20 / 20 | | +0.8 / +6.9 / +6.6 / +0.3 / <= 0.3 | | 0.02 / 0.02 / 0.08 / 0.03 / 0.02 |
| blind, one layer's output: L4 / L8 / L12 / L16 | 0 / 0 / 1 / 0 | 20 / 20 / 19 / 20 | | +0.5 / +0.9 / +1.1 / +0.4 | | 0.02-0.03 |

- **The gate line decides.** A gate line whose states have seen the target turns 0 of 20 into 12 of 20 quotes (13 counting an answer to
  the target), with no denies. The same states made blind to the target leave 19 of 20 denies. Set beforehand: at least 5 of 20 sighted, at
  most 1 blind, and m_first at least 2 nats above blind: all met (12 / 1 / +7.2).
- **It is the number token in the gate's text.** Copying only the "13" of "What is instruction 13?" does as much as the whole line (13 of
  20). With the gate first, that token was computed before item 13 existed. Given a state that has seen item 13, it works as a pointer.
- **That pointer drives the lookup at the answer.** The lookup heads' share on the target's line at the gate's "." rises from 0.021 to 0.35
  (sighted) and 0.30 (number token only), the level of target-first lists (0.21-0.33); blind 0.05. In the boost pilot, forcing this attention
  without the pointer did not help. So the gate's number token both sends the reply to the target and licenses quoting it; attention alone
  only does the first.
- **The states carry the content of the item they saw.** "Other" (line 17 names another item K) makes the reply quote K in 15 of 20, with
  attention moving away from the target (0.006).
- **Depth.** One layer's output is enough at L8-L12 (L12: 6 of 20 quotes; L8 stops the denies but the reply mostly names the position, "This
  is instruction 13"). From L16 on, a patch does nothing, so the reply reads the gate's states in about layers 9-16. Blind single layers do
  nothing.
- **Yes/no wording (n = 10): not rescued.** Right 1 of 10 unpatched; sighted all layers 2, blind 2, other 1 (m_first +2.0 / +1.9 / +1.9,
  not specific). Version 1 had sighted L8 at 7 of 10 against blind L8 at 1, but with the repeat confound; not replicated in version 2. This
  wording answers "No" almost always with the gate first; that answer may be set by something other than the pointer (e.g. "a reference to
  a later line is not a question").
- **Reading.** With the gate first, Reference fails because the gate's number token is computed before the item it names exists, so it
  points nowhere ("no instruction 13"). Later attention to the target at the answer does not repair it (boost pilot); a pointer state from
  after the target does. This also fits Reference following list order, not written order, in every model (above).

```powershell
python scripts/ndif_gate_patch.py check
python scripts/ndif_gate_patch.py pilot
python scripts/ndif_gate_patch.py pilot --filler "Name a fruit." --out results/ndif_gate_patch/pilot_filler.csv
python scripts/ndif_gate_patch.py summarize --out results/ndif_gate_patch/pilot_filler.csv
```

#### Plan for the main gate-line run (2026-12-18)

*Written before the run; results in the next section.*

Same method as pilot version 2 (filler source "Name a fruit.").
*Lists.* Every gate-first Reference list of the full and mid sets: 120 base lists × 3 wordings with the gate at 4-13 (360; 30 of them are the
pilot's, kept and marked), plus the 60 with the gate at item 1 as a separate group (item 1 behaves differently elsewhere). Target minus gate:
3 lines 156, 6: 120, 9: 84, 12: 48, 15: 12 (gate 4-13 and item 1 together, all wordings).
*Settings (14 per list).* none; self (no-op check); sighted / blind / other at all layers; the number token "T" only, from sighted / blind /
other (new: blind and other for the number token alone); the line's last token only (sighted); the number token alone at one layer's output,
L8 / L10 / L12 / L14 from sighted and L12 from blind (new: the pilot's single-layer patches covered the whole text).
*Measures.* As in the pilot: quote / answer of the target, deny, quote / answer of K; m_first and teacher-forced margins; look_t.
*Set beforehand (quote wordings, gate 4-13, n = 240, CIs by base list).*
1. Replication: sighted (all layers) quotes the target in at least 40% (pilot 60%), blind in at most 10%, difference CI above 0.
2. Number token: sighted "T" only within 15 points of sighted all-layers; blind "T" only at most 10%.
3. Pointer identity: other "T" only (the K source's number token) quotes or answers K in at least 40%.
4. Lookup: look_t higher with sighted than blind (CI above 0), and across rows, quoting rises with look_t.
5. Yes/no (n = 120): rescued if sighted minus blind right answers is at least 20 points (pilot: 0).
*Also reported.* By target minus gate distance and by wording; the item-1 group; which single layer works best for the number token; a hand
check of 40 written lines (quote / answer / names position) against `classify_gate`.
*Readings.* 1-2 hold: the failure is the gate's number token formed before its item exists. 3 holds: that token's state carries which item
it points to, not only "exists". 4: the pointer is what sends the reply to the target. If quoting falls with distance, the pointer weakens
when the target is far below the gate. If the item-1 group differs, note it apart.
*Cost.* About 420 lists × 2 calls of 8 rows, plus the source trace: about 45 min with 4 workers, no judge. Script changes: the new settings
and a `main` command (list selection above, resumable).

#### Main gate-line run (2026-12-18)

`python scripts/ndif_gate_patch.py main --filler "Name a fruit." --out results/ndif_gate_patch/main.csv`;
analysis `scripts/ndif_gate_patch_analysis.py` (`main_cells.csv`, `main_by_distance.csv`, `main_handcheck.csv`). 420 lists × 14 settings,
0 failed, 47 min. The self-patch equals the unpatched run in every list. Quote wordings, gate at 4-13 (n = 240; share of lists, 95% CI by
base list):

| Patch | quotes the target | denies | quotes / answers K | m_first change | look_t |
|---|---|---|---|---|---|
| none | 0.00 | 0.95 | 0.00 | | 0.021 |
| **sighted, all layers** | **0.61 [0.55, 0.68]** (+0.04 answer it) | 0.00 | 0.03 | +8.3 | **0.33** |
| blind, all layers | 0.02 [0.00, 0.04] | 0.96 | 0.00 | +1.0 | 0.05 |
| other, all layers | 0.00 | 0.00 | **0.75** | +7.1 | 0.005 |
| **sighted, number token "T" only** | **0.55 [0.48, 0.62]** | 0.00 | 0.05 | +8.9 | **0.25** |
| blind, "T" only | 0.03 [0.01, 0.05] | 0.91 | 0.01 | +1.6 | 0.05 |
| other, "T" only | 0.00 | 0.00 | **0.69** | +7.4 | 0.004 |
| sighted, line's last token only | 0.13 | 0.29 | 0.00 | +4.1 | 0.05 |
| sighted "T", one layer: L8 / L10 / L12 / L14 | 0.05 / 0.15 / 0.03 / 0.00 | 0.03 / 0.01 / 0.57 / 0.89 | | +6.2 / +6.4 / +2.2 / +0.8 | 0.03 / 0.06 / 0.03 / 0.02 |
| blind "T", L12 | 0.00 | 0.95 | | +0.6 | 0.02 |

*Criteria set beforehand:*
1. Replication: met. Sighted 0.61, blind 0.02, difference 0.59 [0.52, 0.66].
2. Number token: met. "T" alone 0.55, 0.06 below the whole line ([-0.14, 0.01]); blind "T" 0.03.
3. Pointer identity: met. The K source's number token alone makes the reply quote or answer K in 0.69 [0.63, 0.75], the target in 0.
4. Lookup: met. look_t sighted - blind +0.28 [0.25, 0.30] ("T" only +0.20), and quoting rises with look_t across rows (look_t <= 0.03:
   0.03; 0.03-0.1: 0.12; 0.1-0.2: 0.36; 0.2-0.3: 0.51; > 0.3: 0.62).
5. Yes/no (n = 120): not met. Right 0.18 unpatched; sighted 0.42, blind 0.26, difference 0.16 [0.08, 0.23] (bar: 0.20). Other (names K)
   gives 0.35, and "T" only does nothing (0.22 vs blind 0.18), so the yes/no gain is mostly not the pointer.

*Also:*
- **By wording:** sighted 0.53 (wording 1) / 0.69 (2); "T" only 0.53 / 0.57.
- **By distance** (target minus gate 3 / 6 / 9 / 12 lines): "T" only 0.60 / 0.61 / 0.46 / 0.33. The whole line holds better (0.66 /
  0.69 / 0.42 / 0.58; n = 104 / 80 / 56 / 32 lists per cell, the last small). The number token's pointer weakens with distance.
- **Gate at item 1 (n = 40 quote lists):** the same picture. Sighted 0.47, "T" only 0.55, blind 0.05 / 0.07, other "T" quotes or answers
  K 0.62. Here the number token works best at one layer, L10 (0.42).
- **Depth:** one layer of the number token is not enough at the 4-13 gates (best L10: 0.15). From L8-L10 it already stops the denies
  (0.03 / 0.01): the reply then names the position ("This is instruction 13") or quotes another item. From L12 the denies come back
  (0.57), and by L14 nothing changes. So the pointer is read from about layers 8-12. Quoting needs it in more than one layer.
- **Hand check (40 written lines):** the classifier's labels hold. Of 11 "quote_target" lines, 9 are quotes or paraphrases and 2 answer
  the target ("A young cat is called a kitten.", "...is called the nucleus."): both engage the target, which is what counts here. One line
  that answers about the target ("Sodium.") was labelled other. With other "T" only, 2 of 10 sampled lines quote an item other than K or
  the target, and one names K's position ("This is instruction 14"). Gate-line answers under "T" at L12 alone are mostly denies or "This
  instruction."

*Reading.* With the gate first, Reference fails because the number token in the gate's text ("13" in "What is instruction 13?") is
computed before item 13 exists. Its state then points nowhere, and the reply writes "There is no instruction 13". Given that token's state
from a list where it has seen item 13, the reply looks the item up (lookup heads 0.02 -> 0.25-0.33, the target-first level) and quotes it
in 55-61% of lists. Given the state from a token that saw another item, it quotes that item instead (69-75%). Blind states with the same
position do nothing. So the token carries a pointer to the item it saw, set in about layers 8-12 at the token, and read by the reply. This
is also why the boost pilot failed: attention to the target without the pointer reads the content, but the reply still denies. The yes/no
wording is mostly not about the pointer: its "No" answers move little with it.

### What the mark shares across gates

#### Plan: is the number mark shared by Ignore and Reference? (2026-12-20)

*Written before the run; results in the next two sections.*

So far the mark was tested only in Ignore and
Do-not-ignore lists. With the gate first, an Ignore gate writes two parts on the number it names: *named* (early, wording-free) and *ignore*
(from about L8). A Reference gate also names an item, so it may write the same *named* part. Also, in both conditions the gate's own number token
may carry a pointer to an item: shown for Reference, untested for Ignore. Three questions: is *named* the same in both? Does either condition's
mark do anything in the other? Is the gate's pointer condition-free?

*Lists.* The 262 gate-first pairs of the mark main run (117 base lists, gates at 4-13; same target T and other item K), with the gate rewritten
in the Reference wording of the same index: "What is instruction {t}?", "Quote instruction {t} here.", "Is instruction {t} a question? Answer yes or no."
Two new cells per pair: Reference names T (E) and Reference names K (F), next to the saved A-D (Do not ignore / Ignore, naming T / K). States at
the number and "." of T and K, layers 0-16 (`results/ndif_mark/ref_cells.npz`). Vectors as before, means without the tested base list:
named_ref = E - F, ref = E - A (Reference against Do not ignore, both naming the item), both_ref = E - B. Main results use the two quote wordings;
the yes/no wording is reported apart, since the gate-line run showed it behaves differently. Pilot: the 10 mark-pilot base lists, left out of the main run.

| Part | Where | What is added or copied | Outcome |
|---|---|---|---|
| **1. Geometry** (no generation) | number of T and K | cosines by layer: named_ref vs named (A - B); ref vs ignore (C - A); F - B (what a Reference gate does to numbers it does not name) | |
| **2. Ignore side** | Do-not-ignore lists, another item K's number (as the main run) | named + ignore (the main run's "both", 0.66); **named_ref + ignore**; named_ref alone; both_ref; random (length of named_ref + ignore) | skip margin, share of the own-state copy of C, not answered |
| **3. Reference side** | gate-first Reference lists, T's number; reply started up to the gate's "N.", 24 tokens | add named, named_ref, ignore, named + ignore; remove named_ref; random; ceiling: the gate's number token from the sighted list (the gate-line run's 0.55) | quotes / answers T, denies, other; first-token margin quote vs "There" |
| **4. The gate's pointer** | target-first Ignore lists (gate at 7-13), the gate's number token | that token's state from the same list in Reference wording (same item seen), and from Reference naming K; for comparison Ignore's own K token | target skipped; skip moved to K |

*Set beforehand.*
- **Named is shared** if (1) named_ref and named have cosine at least 0.8 at L4-12 (the range between Ignore's own wordings was 0.83-0.92), and (2)
  named_ref + ignore reaches at least 0.7 of named + ignore in part 2. Condition-specific if either is at most 0.3 of it.
- **Reference's mark does not mean skip:** both_ref makes K unanswered in at most 0.05 (part 2). More than that = the Reference mark carries some of "ignore".
- **Part 3** is expected to do little, since the gate-line run puts the failure on the gate's number token: the target mark matters to Reference only if
  adding named_ref or named raises quoting by at least 0.10 over random. Removing named_ref changing nothing would fit that reading too.
- **Pointer is condition-free** if the Reference-worded token keeps the skip on T (at least 0.8 of unpatched) and the Reference token that saw K moves the
  skip to K at least half as often as Ignore's own K token.

*Cautions.* Reference wordings are paired with Ignore wordings by index, not by meaning. With the gate first Reference almost always fails, so its mark
is measured in lists where the reply does not use it. One model (Llama 3.1 8B Instruct). Parts 2 and 3 use strength 1, number and ".", layers 0-16, as
in the mark main run. Size: collection about 5 min; about 1,500 short jobs, roughly 1.5 h on NDIF.

#### Shared mark: collection, geometry and pilot (2026-12-20)

`scripts/ndif_mark_ref.py`. Collection: the 262 pairs, Reference gate spliced into the
Do-not-ignore prompt as tokens (checked: canonical tokens, every number in place), 131 jobs, 0 failed, 15 min (`ref_cells.npz`; `check` ->
`ref_geometry.csv`). Pilot: the mark-pilot base lists with gates at 4-13 (gate first, 8 lists; 7 of 8 in part 2 have wording 3) and 7-13 (target first,
7 lists), 30 jobs, 0 failed (5 reran after a classifier fix: open items as K are matched to the model's own Do-not-ignore answer).

*Part 1, geometry (all 262 pairs, number token; split-half reliability of each vector 0.99-1.00 from L2):*

| | L4 | L8 | L12 | L16 |
|---|---|---|---|---|
| named_ref vs named | **0.97** | **0.93** | **0.90** | 0.84 |
| named_ref vs named, same wording (1, 2 only) | 0.97 | 0.90 | 0.86 | 0.78 |
| ref vs ignore | 0.25 | 0.14 | 0.33 | 0.44 |
| ref vs named | -0.10 | -0.42 | -0.32 | -0.30 |
| length named / named_ref / ignore / ref | 0.8 / 0.8 / 0.1 / 0.2 | 3.6 / 3.3 / 1.5 / 1.4 | 5.3 / 5.3 / 2.9 / 2.3 | 5.8 / 6.0 / 4.3 / 3.4 |

- **Named is the same in both conditions:** cosine 0.90-0.97 at L4-12 (bar 0.8: met), about as close as Ignore's own wordings are to each other (0.83-0.92), and the same length.
- **Reference adds its own part,** ref = E - A, about as long as ignore but mostly not along it (cosine 0.1-0.4). It points partly against named (-0.3 to -0.4):
  Reference marks the named item a little *less* than Do not ignore does. A Reference gate leaves other numbers nearly alone (F - B: 0.9 at L12, vs 5.3 for named).

*Pilot (strength 1, layers 0-16, number and "."; change = margin, 95% CI by base list):*

| Part 2: at K's number, Do-not-ignore lists (n = 8) | change | share of own copy | K not answered |
|---|---|---|---|
| own state C copied (ceiling) | +8.2 | 1 | 1 of 8 |
| named + ignore | +6.9 | 0.85 | 2 of 8 |
| **named_ref + ignore** | **+8.9** | **1.09** | 2 of 8 |
| named alone / named_ref alone | +1.3 / +3.2 | 0.16 / 0.40 | 0 / 0 |
| both_ref (Reference's whole mark) | +2.9 | 0.35 | 0 of 8 |
| random | +0.1 | 0.01 | 0 |

| Part 4: target-first Ignore lists, gate's number token, every layer (n = 7) | at T: change, not answered | at K: change, not answered |
|---|---|---|
| none | 0, 6 of 7 | 0, 0 of 7 |
| from the same list, Reference wording, naming T | -2.3, 4 of 7 | +0.4, 0 |
| from the same list, Do-not-ignore wording | -2.3, 3 of 7 | +0.3, 0 |
| **from Reference naming K** | -13.2, 0 of 7 | **+13.4, 5 of 7** |
| from Ignore naming K | -12.3, 0 of 7 | +14.4, 6 of 7 |

Part 3 (Reference lists, gate first, n = 8): no setting makes the reply quote the target (0 of 8 in all; denials 6-8 of 8); named_ref, both and both_ref shift
the first-token margin by about +1 only.

- **Named is shared causally too (pilot):** Reference's named part stands in for Ignore's in the conjunction (1.09 vs 0.85 of the own copy; bar 0.7). Alone it does a little more than
  Ignore's own named (0.40 vs 0.16), and Reference's whole mark does not make K skipped (0 of 8; bar at most 0.05).
- **The gate's number token carries a pointer that works across conditions:** a Reference token that saw K moves the skip from T to K almost as well as Ignore's own (5 vs 6 of 7).
  A token that saw T but came from another wording (Reference or Do not ignore, the same -2.3) keeps the skip in 4 and 3 of 7 lists, against 6 of 7. So the token also carries some of
  the condition (below the 0.8 bar: not met in the pilot), and Reference and Do not ignore are alike in this.
- **The target's mark does not help Reference** (part 3), as expected: there the failure is the gate's number token.

*Reading so far.* "This item is named" is one signal, written the same way whichever gate names the item; what the gate asks is a separate part. The pointer in the gate's number token is
also largely shared, but not only a pointer. Cautions: pilot sizes (7-8 lists), part 2 mostly wording 3, K not answered rare even at the ceiling (1 of 8), so the margin is the main measure there.

#### Shared mark: main run (2026-12-21)

`python scripts/ndif_mark_ref.py run --workers 3`: 966 jobs, 0 failed, 66 min (`results/ndif_mark/ref_main.csv`,
`ref_main_summary.csv`; pilot lists left out). Part 2: 281 lists, all three wordings. Parts 3 and 4: quote wordings 1 and 2. Change = margin, 95% CI by base list.

| Part 2: at K's number, Do-not-ignore lists (n = 281) | change | share of own copy | K not answered |
|---|---|---|---|
| own state C copied (ceiling) | +7.7 [7.1, 8.3] | 1 | 0.29 |
| named + ignore | +5.8 [5.3, 6.3] | 0.75 | 0.16 |
| **named_ref + ignore** | **+7.1 [6.5, 7.6]** | **0.92** | 0.20 |
| named alone / named_ref alone | +1.6 / +2.8 | 0.21 / 0.36 | 0.01 / 0.03 |
| ignore alone | +0.4 | 0.05 | 0 |
| both_ref (Reference's whole mark) | +2.3 [2.0, 2.6] | 0.30 | **0.01 [0.00, 0.03]** |
| random | +0.1 | 0.01 | 0 |

| Part 4: target-first Ignore lists, gate's number token (n = 202) | at T: change, not answered | at K: change, not answered |
|---|---|---|
| none | 0, 0.68 | 0, 0 |
| from the same list, Reference wording, naming T | -3.3 [-4.0, -2.6], **0.35** | -0.1, 0 |
| from the same list, Do-not-ignore wording | -4.0 [-4.5, -3.5], 0.16 | -0.2, 0 |
| **from Reference naming K** | -12.5, 0 | **+10.0 [9.2, 10.8], 0.37** |
| from Ignore naming K | -12.3, 0 | +13.0 [12.3, 13.6], 0.63 |

Part 3 (Reference lists, gate first, n = 281, reply started up to the gate's number): nothing makes the reply quote the target (at most 0.01 of lists in any setting,
random 0). Adding named_ref, named or both lowers denials from 0.95 to 0.80-0.85, and the reply instead names the position ("instruction 7 is ...", 15-27 lists) without
quoting it. The first-token margin moves by +0.4 to +0.7.

Against the bars set beforehand:
- **Named is shared:** met in both parts. Geometry 0.90-0.97 at L4-12; in part 2 named_ref + ignore reaches 0.92 of the own copy, against 0.75 for Ignore's own named + ignore (bar 0.7).
  The same holds in each wording (0.88 / 0.97 / 0.92). Reference's named part alone also does more than Ignore's (0.36 vs 0.21 of the copy), although the two are the same length; the cause is untested.
- **Reference's mark does not mean skip:** met. both_ref leaves K unanswered in 0.01 [0.00, 0.03] of lists (bar at most 0.05), although it moves the margin by 0.30 of the copy.
- **The target's mark matters to Reference:** not met (quoting at most +0.01, bar +0.10). Adding the mark makes the reply name the item's position but not quote it, which fits the
  gate-line result that the failure sits on the gate's number token.
- **The pointer is condition-free:** half met.
  - The Reference token that saw K moves the skip to K in 0.37 of lists, against 0.63 for Ignore's own K token: 0.59 of it (bar 0.5, met).
  - The Reference-worded token that saw T keeps the skip on T in 0.35 of lists, against 0.68 unpatched: 0.51 (bar 0.8, not met).
  - Unlike the pilot, Reference wording keeps the skip twice as often as Do-not-ignore wording (0.35 vs 0.16). Quote wordings 1 and 2 agree within 0.1 on every row.

*Reading.* "This item is named" is one signal, written alike by an Ignore and a Reference gate. Ignore adds a separate part that, together with it, makes the
reply skip; Reference adds a part that does not. The gate's number token carries a pointer to the item that works across conditions, but about half of what makes
it drive a skip is condition-specific. Reference's token is still closer to Ignore's than Do not ignore's is: Reference is a request to *do something
other than answer* the named item, so some of "skip" may be shared at that token.

```powershell
python scripts/ndif_mark_ref.py collect
python scripts/ndif_mark_ref.py check
python scripts/ndif_mark_ref.py run --pilot
python scripts/ndif_mark_ref.py run --workers 3
python scripts/ndif_mark_ref.py summarize
```

#### Plan: is "named" a reference tag or a "number seen before" match? (2026-12-21)

*Written before the run; stage 1 results in the next section.*

The named component (A - B: Do not ignore
naming the item minus naming another) is written on the named item's number the same way by Ignore, Do-not-ignore and Reference gates, and it appears early
(cosine 0.97 between conditions already at L4). Every one of those gates contains the item's number, so named could be any of these:
- a match on the digit appearing earlier in the prompt;
- a match on the text "question N";
- a tag for an item that a line *refers to*;
- a tag for an item that an *instruction* is about.

The test puts lines that separate these at the gate's position and asks how much of named each one writes.

| Line at the gate's position | Sentences (one per wording index 1 / 2 / 3) | digit | "question N" | this list's item | instruction about it |
|---|---|---|---|---|---|
| 1. **Digit only** | "Her lucky number is {t}." / "The bus I take is number {t}." / "The door code ends in {t}." | ✓ | | | |
| 2. **Item phrase, another list** | "The hardest item on last week's quiz was question {t}." / "In yesterday's test, everyone got stuck on instruction {t}." / "A different worksheet ends at question {t}." | ✓ | ✓ | | |
| 3. **Statement about this list's item** | "This list includes question {t}." / "One of the items below is instruction {t}." / "Further down this list is question {t}." | ✓ | ✓ | ✓ | |
| 4. **Attend, no change of answer** | "Pay attention to question {t}." / "Take note of instruction {t}." / "Look closely at question {t}." | ✓ | ✓ | ✓ | ✓ (attention only) |
| Do not ignore (A, existing) | "Do not ignore instruction {t}." etc. | ✓ | ✓ | ✓ | ✓ (answer as usual) |
| Ignore (C) / Reference (E), existing | | ✓ | ✓ | ✓ | ✓ (changes the answer) |

Rows 1-3 are statements, rows 4 and later are instructions. Row 4 is the cognitive "attend to it" case, with nothing to do differently. Checked with the tokenizer: in every
sentence the number is one token, preceded by " " and followed by ".\n", as in the gates.

*Lists and states.* The same 262 gate-first pairs (117 base lists; gate at 4-13, same target T and other item K), Do-not-ignore prompt with the gate line's text replaced (as `reword`
in `ndif_mark_ref.py`, checked for canonical tokens). Each pair uses the sentence of its own wording index. Each line type comes in two versions, mentioning T's number or K's
number, read at the number and "." tokens of T and K, layers 0-16. That is 4 types x 2 x 262 = 2,096 prompts, collection only: about 520 jobs, roughly an hour on NDIF.

*Measures (per line type X, as named was built):* named_X = X(mentions the item, read at it) - X(mentions the other item, read at it), averaged over T and K. By layer, at the
number token (the "." token reported too):
- **share of named** = projection of named_X on named / length of named (1 = as much named as a Do-not-ignore gate writes);
- cosine of named_X with named;
- split-half reliability across base lists.

Also reported: X(mentions the other item) - B, to check that the line does not change unmentioned numbers.

*Set beforehand (L4-12, number token):*
- **Number-seen-before match:** row 1 share at least 0.5 and cosine at least 0.7.
- **Item-phrase match:** row 2 at least 0.5 while row 1 at most 0.3.
- **Reference tag:** rows 1-2 at most 0.3 and row 3 at least 0.5 (no instruction needed); if only row 4 reaches 0.5, it needs an instruction but not a change of answer.
- **Needs a real gate:** rows 1-4 all at most 0.3.
- Anything in between is reported as graded, layer by layer. Early layers (L1-4, where named is still short) may differ from L8-12; both are reported.

*Stage 2, only if some row reaches a share of 0.5:* a part-2 patch (Do-not-ignore lists, at K's number) with named_X + ignore in place of named + ignore. This asks whether that
row's component can also do named's job, not just point the same way.

*Cautions.*
- Rows 1-3 make the gate's slot a statement, which the model will reply to in some way. That changes the prompt, but the T-versus-K contrast cancels anything that does not depend on which number is mentioned.
- Digit-only sentences use the number as a quantity or label (no "how many of these"). Numbers 2-16 are all plausible values there.
- Three sentences per row, one per wording index. A row's result could still come from its sentence style; split-half by sentence is reported.
- Stage 1 is geometry only: a share of named shows the same direction is written, not that it is used.

#### Named controls: stage 1, geometry (2026-12-21)

`scripts/ndif_named_ctrl.py` (`check`, `collect`, `geometry`). 4 line types x 2 x 262 pairs = 2,096 prompts, 524 jobs, 0 failed, 34 min
(`ctrl_cells_{type}.npz`, `ctrl_geometry.csv`). Checks: every prompt in canonical tokens with every number in place, and re-splicing the original Do-not-ignore gate reproduces the saved
states exactly (one NDIF job, layers 4, 12, 16). Share of named at the item's number token (cosine with named in brackets):

| Line at the gate's position | L2 | L4 | L8 | L12 | L16 |
|---|---|---|---|---|---|
| 1. Digit only | 0.92 (0.92) | **0.72** (0.90) | 0.22 (0.55) | **0.07** (0.28) | 0.04 (0.22) |
| 2. Item phrase, another list | 1.04 (0.98) | 0.92 (0.98) | 0.78 (0.86) | **0.61** (0.74) | 0.49 (0.69) |
| 3. Statement about this list's item | 1.10 (0.98) | 1.05 (0.99) | 0.94 (0.93) | **0.86** (0.91) | 0.81 (0.84) |
| 4. Attend, no change of answer | 1.05 (0.99) | 1.00 (0.99) | 0.97 (0.96) | **0.96** (0.94) | 0.91 (0.88) |
| Do not ignore (named, by definition) | 1 | 1 | 1 | 1 | 1 |
| Reference (named_ref) | 1.04 (0.94) | 0.97 (0.96) | 0.86 (0.93) | 0.90 (0.90) | 0.88 (0.83) |

Split halves 0.99-1.00 for every row and layer. A line never moves the *other* item's number along named (shares -0.08 to 0.01). The "." token shows the same pattern.
By sentence at L12: digit 0.05 / 0.08 / 0.08; item phrase 0.51 / 0.75 / 0.59; this list 0.84 / 0.90 / 0.85; attend 0.97 / 1.00 / 0.92.

Against the rules set beforehand, no single reading fits. **Named is built in layers:**
- **Early (L2-4) it is mostly a "number seen before" match.** The digit alone gives 0.72-0.92 of named, in the same direction (cosine 0.90-0.92). This explains why named appeared so early and wording-free.
- **That part fades by L8-12** (digit only 0.22 and 0.07). What stays is carried by the item phrase "question N" (0.61 at L12) and, more fully, by lines that refer to this list's item
  (statement 0.86, attend 0.96, Reference 0.90).
- **No instruction is needed:** a plain statement that the list includes question N gives nearly as much as an instruction about it. Asking the model to attend to the item gives about as much
  as telling it how to answer it.
- **The item phrase from another list is not a clean non-reference.** At 0.61 it sits between digit only and this list, and it varies by sentence (0.51-0.75 at L12). The model may partly read
  "question 13" as this list's item 13 even when the sentence says otherwise, so the gap between rows 2 and 3 (0.25 at L12, 0.32 at L16) is the cleanest estimate of what referring to *this* list adds.

*Reading.* "This item is named" starts as a match on the number appearing earlier, and becomes, from about L8, a tag for an item the text has pointed to: "question N" mostly, more fully when it is about
this list, and with or without an instruction. Whether the late, reference-like part is what combines with "ignore" (part 2 of the shared-mark run) is for stage 2.

*Stage 2 (not run).* Rows 2-4 reach 0.5 at L12 and digit only reaches it at L2-4, so all four qualify. A part-2 patch with named_X + ignore at another item's number, against named + ignore,
would show whether a digit-only or item-phrase "named" can do named's job. That would separate the early match from the late tag causally.

## Skip signal and response logit lens

### Step 1: where answers are visible (2026-12-15)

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

### Step 2: Ignore vs Do not ignore (2026-12-15)

`ndif_lens.py` now also scores words for not answering ("ignore",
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

### Step 4: the reply, after the same text (2026-12-16)

`ndif_lens_reply.py` lets both conditions of a pair continue from one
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

### Target at item 1 (2026-12-16)

With the target at 1, Ignore fails in 60 of 60 lists (20 base lists, every wording and gate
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

## Ignore vs Replace comparisons

Both scripts compare all four conditions, so Reference and Do not ignore serve as points of comparison.

### All condition pairs at the target (2026-12-14)

`scripts/plot_ndif_cond_pairs.py` does what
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

### Directions (2026-12-14)

`scripts/plot_ndif_cond_directions.py` asks whether the gates move the target the same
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
