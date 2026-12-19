"""Write results/summary/summary.html: one self-contained page, figures embedded (run make_summary_figures.py first).

    python scripts/make_summary_page.py
"""
import base64
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results" / "summary"

# (part heading) or (figure file, title, goal, method, [results], caption note or "")
PAGE = [
    "Behaviour: 13 models",
    ("01_baseline", "Can the models do plain lists?",
     "Make sure errors with gates are not just errors with lists.",
     "225 short instructions in lists of 1 to 32, no gate. Gating lists then use only easy items.",
     ["Accuracy stays at 92% or more at every multi-item length, and at 98% or more for the larger models.",
      "Llama 3B and Qwen 9B drop at 32 items. Single instructions are slightly worse than short lists in the smallest models."],
     "Closed items only. The y-axis starts at 80%."),
    ("02_gate_followed", "Are gates followed, and does order matter?",
     "Compare Ignore, Reference, Replace and Do not ignore, with the gate before or after its target.",
     "16-item lists; one item is a gate naming another (“Ignore question 7.”). 120 base lists × 3 wordings per condition.",
     ["Reference works better with the target first in all 13 models. So does Replace, except in Sonnet 4.6 (and Qwen 9B, which almost never does it).",
      "Ignore varies by family: Qwen rarely follows it, and Claude 4.x does better with the gate first.",
      "Gates barely disturb the other items (about 0.5% errors at most)."],
     "Lists with the gate or target at item 1 are left out (see 11). Bars: 95% CI."),
    ("03_listed_vs_written", "Is it the order read or the order written?",
     "Separate the order in the prompt from the order in the reply.",
     "Same lists, answered from last to first, compared with the normal-order replies.",
     ["<b>Reference depends on reading order:</b> listing the gate first hurts in most models (hardly in Sonnet and Opus 4.6), while writing order matters little.",
      "<b>Ignore</b> is mostly helped by writing the gate’s line first. In Llama and Gemma 12B it is also hurt by listing the gate first.",
      "<b>Replace</b> is usually better when the target is written first."],
     "Gemma 4B is left out (it could not keep to the reverse format)."),
    "Inside Llama 3.1 8B: where the information is",
    ("04_target_line", "Does the gate change how the target is read?",
     "Find where and when the gate changes the target’s own line.",
     "Activations from matched lists that differ only in the gate line (360 per condition).",
     ["With the gate first, the target’s line changes from about layer 12; with the target first it cannot.",
      "By layer 12, both the condition and “this is the target” can be decoded almost perfectly.",
      "Ignore and Replace partly share a direction. Reference changes the target least and has little direction of its own."],
     "A, C: end of the target’s instruction line. Bands: 95% CI."),
    ("05_positions", "Does the model track where the gate and target are?",
     "Test whether positions are represented, and whether every condition uses the same code.",
     "Linear decoders for gate and target position, tested on held-out lists and on the other conditions.",
     ["Both positions can be read at the prompt’s end from about layer 12, in every condition.",
      "Ignore keeps both positions through the late layers; in the other conditions they weaken around layer 24.",
      "The code is largely shared: decoders trained on other conditions keep most of their accuracy."],
     "B, C: correlation beyond what the current line’s position already gives."),
    ("06_logit_lens", "Does Ignore suppress the answer?",
     "Look for an “answer” signal competing with a “skip” signal.",
     "Logit lens: log-probability of the answer and of skip words at each layer, above unrelated answers. Lists where Ignore was followed.",
     ["Gate first: the answer still appears on reading, but weaker, and skip words rise.",
      "Target first: the gate line does not call the answer up again.",
      "In the reply, the skip signal comes one token before the answer could. There is no sign of the answer rising and then being pushed down."],
     "Word answers only. Skip words are scored differently in the prompt (columns 1–2) and reply (3–5), so don’t compare their sizes."),
    "Llama 3.1 8B: what causes ignoring",
    ("07_patching", "Where is the Ignore signal carried?",
     "Find which tokens and layers hold the difference between Ignore and Do not ignore.",
     "Copy activations between matched lists, one layer at a time; measure the shift between skipping and answering (446 pairs).",
     ["The signal sits in the prompt until about layer 12, then in the target’s number in the reply (layers 16–24).",
      "The target line’s last token carries nothing. Its number does (see 9)."],
     "Gates at items 4–13. Share = part of the difference between conditions that the copy moves (median)."),
    ("08_skip_vector", "Does that signal cause skipping?",
     "Add or remove the average Ignore signal and see what the model writes.",
     "Skip vector = mean Ignore − Do not ignore activation at the target’s number in the reply (layer 16), estimated without the tested list.",
     ["<b>Removing it</b> brings the answer back: 97% → 14% unanswered with the target first, 91% → 58% with the gate first.",
      "<b>Adding it</b> rescues most failed Ignore lists (6% → 99% and 22% → 78%), without harming later items.",
      "It does less where Ignore was not asked for: 19% and 50% unanswered in Do-not-ignore lists, 7–10% at other items. It never works at item 1."],
     "Vectors are added at twice their natural strength. At natural strength: 86% and 60% in the failed lists."),
    ("09_where_held", "Which prompt tokens hold it?",
     "Compare the gate line with the target’s own line.",
     "Swap chosen prompt tokens between conditions at every layer at once.",
     ["<b>Gate first, two routes:</b> the gate line’s end, and a mark on the target’s <i>number</i>. The question itself matters much less, and other lines hardly at all.",
      "<b>Target first, one route:</b> after the gate, only the gate line’s end matters."],
     "Shares overlap, so they do not add up to 1."),
    ("10_named_ignore", "What is the mark made of?",
     "Split the mark into “the gate names me” and “the gate says ignore”.",
     "Estimate each part by changing only which item the gate names or what it says; add them to another item’s number.",
     ["Each part alone does almost nothing; together they do about two thirds of what a real mark does. The same holds with vectors from other wordings.",
      "“Named” is specific to the item and fades with distance. “Ignore” is the same for every number."],
     "Do-not-ignore lists, gate first (116 lists). “Both” fell just short of the 0.70 bar set beforehand."),
    ("11_item1", "Why is item 1 so hard to ignore?",
     "Explain why Ignore fails when the target is item 1.",
     "Renumber or move the target, add filler before the list, and read the skip signal in the reply (B–D: Llama 8B).",
     ["10 of 13 models never ignore item 1 after a later gate.",
      "Neither its place, its number nor its distance from the prompt’s start explains it alone. Filler makes item 2 worse.",
      "The skip signal never reaches the reply. Supplying it (8) gives a blank and then the answer, so there is a second problem."],
     "B: reply started with the list’s own numbers. C: filler of 200 tokens unless marked. B and C use 60 lists per bar."),
    ("12_knockout", "Does the reply read the gate directly? <span class='tag'>pilot</span>",
     "Test what the reply needs to see in order to skip.",
     "Block attention from the reply’s target line to chosen prompt tokens, at all layers (10 lists per order).",
     ["Blocking the gate line brings answers back: 9 → 3 of 10 unanswered with the gate first, 9 → 0 with the target first.",
      "Blocking the target’s number also hides the question (“There is no instruction 13”), so this test cannot isolate the mark."],
     "Change in log-odds of skipping against answering."),
    "Llama 3.1 8B: why Reference fails with the gate first",
    ("13_attention_boost", "Is it a lack of attention? <span class='tag'>pilot</span>",
     "Test whether more attention to the target fixes “There is no instruction 13”.",
     "Find the heads that look the target up when Reference works, then boost attention to the target at the gate’s answer (20 lists).",
     ["With the gate first, the reply hardly looks at the target (0.02 vs 0.27).",
      "Boosting makes the model read the text, but it still writes “There is no…” every time: 0 of 20 quotes in every setting."],
     "Dotted line: the average change the first word would need."),
    ("14_gate_patch", "Is it the gate’s own number token?",
     "Test whether the “13” in “What is instruction 13?” fails because it was read before item 13.",
     "Replace the gate’s activations with ones from the same gate placed after the list, where it saw the target, saw another item K, or was blocked from seeing the target (420 lists).",
     ["<b>Yes.</b> Replacing that one token gives 55% quotes (0% before). The blocked version gives 3%.",
      "The token carries <i>which</i> item it saw: a token that saw K makes the model quote or answer K (69%).",
      "It is read in about layers 8–12 and weakens with distance.",
      "The yes/no wording (“Is instruction 13 a question?”) is mostly not explained by this: 42% vs 26%, below the 20-point bar set beforehand."],
     "T = target. “Never saw” = attention to the target blocked."),
]

ALSO = [
    ("“Find item T.” added before Reference", "Llama 8B: little help with the gate first (9% → 15%), more with the target first (51% → 65%)."),
    ("Is the gate a boundary in the list?", "No. Items on either side of the gate are no further apart than other items two apart."),
    ("Is the target set apart from other items?", "Slightly, at layers 12–16 with the gate first, and more under Ignore than Do not ignore."),
    ("How is position coded?", "Gate position is close to a line at layers 12–16; target position is ordered but curved."),
    ("Is the mark seen again in the reply?", "Yes, at the target’s number and not before it. Whether the reply copies it from the prompt is untested."),
    ("Is there a general “ignore” signal at the gate line’s end?", "Mostly tied to the gate’s wording. A wording-independent part shows only when removing it with the target first."),
    ("Garbled text with the KV cache", "A fault on NDIF’s side: editing attention inputs there loses the cache. Our runs avoid it; the report is drafted but not sent."),
]

CAVEATS = [
    "Everything from 4 on, except 11A, is one model: Llama 3.1 8B Instruct.",
    "12 and 13 are pilots with 10–20 lists.",
    "Open-ended answers were judged by an LLM and not yet reviewed by hand.",
    "The mechanism tests for Ignore mostly use lists where Ignore worked. Replace has had only one small causal check.",
]

CSS = """
:root{--ink:#1f1e1b;--sub:#55544e;--line:#e4e3dd;--bg:#faf9f5}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15.5px/1.5 "Segoe UI",system-ui,sans-serif}
main{max-width:1080px;margin:0 auto;padding:40px 24px 64px}
h1{font-size:30px;line-height:1.2;margin:0 0 8px}h2{font-size:21px;margin:52px 0 14px;padding-top:18px;border-top:2px solid var(--ink)}
h3{font-size:17.5px;margin:0 0 8px}.lead{color:var(--sub);margin:0 0 22px;max-width:75ch}
section{background:#fff;border:1px solid var(--line);border-radius:8px;padding:20px 22px;margin:0 0 18px;break-inside:avoid}
img{display:block;width:100%;height:auto;margin:12px 0 4px}.small img{max-width:860px}
ul{margin:8px 0 0;padding-left:20px}li{margin:3px 0}.gm{margin:0;color:var(--sub)}.gm b{color:var(--ink)}
.note{font-size:13px;color:var(--sub);margin:0 0 8px}.tag{font-size:12px;font-weight:600;border:1px solid #9c9b94;border-radius:4px;padding:1px 6px;color:var(--sub)}
table{border-collapse:collapse;width:100%}td{border-top:1px solid var(--line);padding:8px 12px 8px 0;vertical-align:top}td:first-child{width:38%;font-weight:600}
@media print{body{background:#fff;font-size:12px}main{padding:0;max-width:none}section{border:0;padding:8px 0}}
"""


def img(name, alt):
    data = base64.b64encode((OUT / "figures" / f"{name}.png").read_bytes()).decode()
    return f'<img alt="{alt}" src="data:image/png;base64,{data}">'


def main():
    h = ["<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>",
         f"<title>Deliberate ignoring: summary of analyses</title><style>{CSS}</style></head><body><main>",
         "<h1>Deliberate ignoring: summary of analyses</h1>",
         "<p class='lead'>Lists of 16 short instructions in which one item, the <b>gate</b>, tells the model what to do with another, the <b>target</b>: "
         "ignore it, don’t ignore it, refer to it, or replace its answer. Results to 18 December 2026.</p>",
         "<section><h3>Working model (Llama 3.1 8B)</h3>", img("00_working_model", "Diagram of how gates act, by condition and order"),
         "<p class='note'>A reading of tests 4–14, not a result in itself. L = layer.</p></section>"]
    n = 0
    for p in PAGE:
        if isinstance(p, str):
            h.append(f"<h2>{p}</h2>")
            continue
        n += 1
        f, title, goal, method, res, note = p
        assert int(f[:2]) == n, f
        cls = " class='small'" if n in (7, 8, 9, 12) else ""
        h.append(f"<section{cls}><h3>{n}. {title}</h3><p class='gm'><b>Goal.</b> {goal}<br><b>Method.</b> {method}</p>"
                 + img(f, title.split(" <")[0]) + (f"<p class='note'>{note}</p>" if note else "")
                 + "<ul>" + "".join(f"<li>{r}</li>" for r in res) + "</ul></section>")
    h.append("<h2>Also checked</h2><section><table>" + "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in ALSO) + "</table></section>")
    h.append("<h2>Keep in mind</h2><section><ul>" + "".join(f"<li>{c}</li>" for c in CAVEATS) + "</ul></section></main></body></html>")
    (OUT / "summary.html").write_text("\n".join(h), encoding="utf-8")
    print("wrote", OUT / "summary.html", (OUT / "summary.html").stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
