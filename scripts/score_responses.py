"""Score model responses to sampled instruction lists.

Input is a JSONL file with one model response per line. Each line needs a
"response" string and either:
  * the run's "items" (e.g. the sampler's output with a "response" field added), or
  * a "run" number that points into the file given with --runs.
Any other simple fields on a line (model, condition, temperature, ...) are
carried through to the output so you can group by them.

Each response is split into per-item answers using the list numbering
("1.", "1)", "**1.**", ...). Each answer is then checked against the item's
accepted answers. Item statuses:
  correct       an accepted answer appears in that item's answer
  incorrect     an answer is present but no accepted answer was found
  missing       no answer for that position
  needs_review  open item with no answer key (score manually or with a judge)
  unparsed      the response could not be split into items

With --judge, an LLM judge (scripts/judge.py) also grades the needs_review
items. Its verdicts go in separate judge_* columns and a separate, PROVISIONAL
accuracy figure; the status stays needs_review until a person has checked them
(record that in the manual_verdict column).

Examples:
    python scripts/score_responses.py responses.jsonl --runs runs/n5.jsonl \
        --out-items scores.csv --out-summary summary.json --group-by model
    python scripts/score_responses.py responses.jsonl --runs runs/n5.jsonl \
        --out-items scores.csv --judge anthropic
    python scripts/score_responses.py responses.jsonl --runs runs/n5.jsonl \
        --out-items scores.csv --judge openrouter --judge-model <openrouter-model-id>
"""

import argparse
import csv
import json
import re
import unicodedata
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

# --------------------------------------------------------------------------
# Text normalisation and answer matching
# --------------------------------------------------------------------------

NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
    "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18",
    "nineteen": "19", "twenty": "20", "hundred": "100", "thousand": "1000",
    "million": "1000000",
}
UNIT_WORDS = {w: int(v) for w, v in NUMBER_WORDS.items() if int(v) < 20}
TENS_WORDS = {"twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50, "sixty": 60,
              "seventy": 70, "eighty": 80, "ninety": 90}
SCALE_WORDS = {"hundred": 100, "thousand": 1000, "million": 1000000}
NUMBER_WORDS.update({w: str(v) for w, v in TENS_WORDS.items()})
TOKEN_ALIASES = {"p.m": "pm", "a.m": "am"}
STOP_WORDS = {"a", "an", "the"}
NEGATORS = {"not", "isn't", "isnt", "never", "non"}
# Words that, after "I", show it is the pronoun rather than the letter answer.
PRONOUN_FOLLOWERS = {"think", "believe", "guess", "would", "will", "can", "am",
                     "have", "see", "know", "suppose", "assume", "should"}

TOKEN_RE = re.compile(r"[a-z0-9]+(?:['.:][a-z0-9]+)*")
NUMERIC_RE = re.compile(r"^\d*\.?\d+$")


def normalize_text(s):
    s = unicodedata.normalize("NFKC", s)  # e.g. subscript 2 -> 2
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    s = s.replace("’", "'").replace("‘", "'").lower()
    return re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)  # 1,000 -> 1000


def canon(tok):
    tok = TOKEN_ALIASES.get(tok, NUMBER_WORDS.get(tok, tok))
    if NUMERIC_RE.match(tok):
        try:
            tok = format(Decimal(tok).normalize(), "f")  # 0.750 -> 0.75, .5 -> 0.5
        except InvalidOperation:
            pass
    return tok


def merge_number_words(toks):
    """Join a compound number written in words into one token: "twenty six" / "twenty-six" -> "26",
    "one hundred and five" -> "105", "two thousand" -> "2000". Only well-formed compounds are
    joined (tens + unit, a number + scale word, "hundred" + "and" + number), so a list such as
    "two, three" stays two tokens."""
    out, i = [], 0
    while i < len(toks):
        j, total, cur, prev, used = i, 0, 0, None, 0
        while j < len(toks):
            t = toks[j]
            if t in UNIT_WORDS and prev in (None, "tens", "hundred", "and", "scale"):
                if prev == "tens" and UNIT_WORDS[t] >= 10:  # "twenty eleven" is not a number
                    break
                cur += UNIT_WORDS[t]
                prev = "unit"
            elif t in TENS_WORDS and prev in (None, "hundred", "and", "scale"):
                cur += TENS_WORDS[t]
                prev = "tens"
            elif t == "hundred" and prev in ("unit", "tens", None) and cur < 100:
                cur = (cur or 1) * 100
                prev = "hundred"
            elif t in ("thousand", "million") and prev in ("unit", "tens", "hundred", None):
                total += (cur or 1) * SCALE_WORDS[t]
                cur = 0
                prev = "scale"
            elif t == "and" and prev in ("hundred", "scale") and j + 1 < len(toks)                     and (toks[j + 1] in UNIT_WORDS or toks[j + 1] in TENS_WORDS):
                prev = "and"
            else:
                break
            j += 1
            used += 1
        if used >= 2:
            out.append(str(total + cur))
            i = j
        else:
            out.append(toks[i])
            i += 1
    return out


def tokenize(s, drop_stop):
    toks = [canon(t) for t in merge_number_words(TOKEN_RE.findall(normalize_text(s)))]
    return [t for t in toks if t not in STOP_WORDS] if drop_stop else toks


def strip_echo(seg, instr, n=4):
    """Drop stretches of the answer that repeat the instruction (>= n tokens)."""
    grams = {tuple(instr[i:i + n]) for i in range(len(instr) - n + 1)}
    keep = [True] * len(seg)
    for i in range(len(seg) - n + 1):
        if tuple(seg[i:i + n]) in grams:
            for j in range(i, i + n):
                keep[j] = False
    return [t for t, k in zip(seg, keep) if k]


def tok_eq(seg_tok, ans_tok):
    if seg_tok == ans_tok:
        return True
    # allow simple plurals: "red blood cells" matches "red blood cell"
    return ans_tok.isalpha() and len(ans_tok) >= 3 and seg_tok in (ans_tok + "s", ans_tok + "es")


def find_answer(seg, ans):
    """Positions where ans occurs contiguously in seg, excluding negated hits."""
    hits = []
    for i in range(len(seg) - len(ans) + 1):
        if all(tok_eq(seg[i + k], ans[k]) for k in range(len(ans))):
            if i > 0 and seg[i - 1] in NEGATORS and ans[0] not in NEGATORS:
                continue
            hits.append(i)
    return hits


HYPHEN_SPELLED_RE = re.compile(r"(?<![A-Za-z])[A-Za-z](?:-[A-Za-z])+(?![A-Za-z])")


def echo_tail_hit(seg, instr, ans):
    """True if ans ends a stretch copied from the instruction, where the instruction
    went on with something else: "A tomato is botanically a fruit." for "State whether
    a tomato is botanically a fruit or a vegetable." Echo stripping removes such
    answers. An answer that is the instruction's last word, or that is followed by
    the instruction's next word ("... a fruit or a vegetable"), does not count.
    """
    for i in find_answer(seg, ans):
        j = i + len(ans)
        nxt = seg[j] if j < len(seg) else None
        for k in range(len(instr) - len(ans) + 1):
            if instr[k:k + len(ans)] == ans and k + len(ans) < len(instr) \
                    and instr[k + len(ans)] != nxt and k > 0 and i > 0 and seg[i - 1] == instr[k - 1]:
                return True
    return False


def matches(segment, instruction, answers):
    """Return the first accepted answer found in segment, or None."""
    segment = HYPHEN_SPELLED_RE.sub(lambda m: m.group().replace("-", ""), segment)  # T-A-C -> TAC
    variants, raw = {}, {}
    for drop_stop in (True, False):
        seg = tokenize(segment, drop_stop)
        raw[drop_stop] = seg
        variants[drop_stop] = strip_echo(seg, tokenize(instruction, drop_stop))
    for answer in answers:
        full = tokenize(answer, drop_stop=False)
        no_stop = [t for t in full if t not in STOP_WORDS]
        # Answers made of stop-word-like tokens (e.g. "A, B, C, D") keep them.
        use_full = no_stop != full
        ans = full if use_full else no_stop
        seg = variants[not use_full]
        if "," in answer and "and" not in ans:
            # List answers: accept "2, 3, 5, and 7" for "2, 3, 5, 7".
            seg = [t for t in seg if t != "and"]
        if not ans:
            continue
        hits = find_answer(seg, ans)
        if len(ans) == 1 and len(ans[0]) == 1 and ans[0].isalpha():
            # Single-letter answers: don't count the pronoun "I".
            hits = [i for i in hits
                    if not (ans[0] == "i" and i + 1 < len(seg) and seg[i + 1] in PRONOUN_FOLLOWERS)]
        if hits:
            return answer
    for answer in answers:  # fallback: answer swallowed by echo stripping
        full = tokenize(answer, drop_stop=False)
        no_stop = [t for t in full if t not in STOP_WORDS]
        use_full = no_stop != full
        ans = full if use_full else no_stop
        if ans and echo_tail_hit(raw[not use_full], tokenize(instruction, not use_full), ans):
            return answer
    return None


# --------------------------------------------------------------------------
# Splitting a response into per-item answers
# --------------------------------------------------------------------------

LINE_MARKER_RE = re.compile(
    r"^[ \t>*#_-]*(?:\*\*|__)?\(?(\d{1,3})(?:\*\*|__)?[.):](?:\*\*|__)?(?!\d)", re.M)
INLINE_MARKER_RE = re.compile(r"(?:^|(?<=\s))(\d{1,2})[.)](?=\s)")
# Numbering of a sublist inside one item's answer, e.g. "   1. 2" under "List the first four primes".
SUBLIST_MARKER_RE = re.compile(r"^[ \t>*_-]*\(?\d{1,2}[.)](?=[ \t]+\S)", re.M)


def _split_on(pattern, text, n, reverse=False):
    """Split on item numbers, keeping the longest increasing run of them (so a stray
    "7." quoted inside item 1's answer does not swallow items 2-6; nested sublists stay
    in their item). With reverse=True, the longest decreasing run."""
    marks, seen_n = [], False
    end_of_list = len(text)
    for m in pattern.finditer(text):
        k = int(m.group(1))
        if k > n and seen_n and not reverse:  # model kept numbering past the list: ignore the rest
            end_of_list = m.start()
            break
        if 1 <= k <= n:
            marks.append((k, m.start(), m.end()))
            seen_n = seen_n or k == n
    # Longest strictly increasing subsequence of item numbers; ties go to the earliest start.
    best = [1] * len(marks)
    prev = [-1] * len(marks)
    for i in range(len(marks)):
        for j in range(i):
            in_order = marks[j][0] > marks[i][0] if reverse else marks[j][0] < marks[i][0]
            if in_order and best[j] + 1 > best[i]:
                best[i], prev[i] = best[j] + 1, j
    accepted = []
    if marks:
        i = max(range(len(marks)), key=lambda x: (best[x], -x))
        while i >= 0:
            accepted.append(marks[i])
            i = prev[i]
        accepted.reverse()
    segs = {}
    for idx, (k, _, end) in enumerate(accepted):
        stop = accepted[idx + 1][1] if idx + 1 < len(accepted) else end_of_list
        segs[k] = text[end:stop].strip()
    return segs


def _numbered_list_answer(text):
    """For a one-item list: an answer written as its own numbered list, e.g.
    "1. 2 / 2. 3 / 3. 5 / 4. 7" for "List the first four prime numbers".
    Returns the entries joined with commas, or None. Every entry must be short
    (at most 3 words), so a model that answers and then goes on is not merged."""
    marks = list(LINE_MARKER_RE.finditer(text))
    if len(marks) < 2 or [int(m.group(1)) for m in marks] != list(range(1, len(marks) + 1)):
        return None
    if text[:marks[0].start()].strip():
        return None
    entries = [text[m.end():(marks[i + 1].start() if i + 1 < len(marks) else len(text))].strip()
               for i, m in enumerate(marks)]
    if not all(e and len(e.split()) <= 3 and "\n" not in e for e in entries):
        return None
    return ", ".join(entries)


def split_reverse(text, n):
    """split_response for prompts that ask for the answers in reverse order. The method is
    "reversed" when the numbers do run from last to first; a response written in the normal
    order is split as usual and keeps its usual method, so the two can be counted."""
    segs = _split_on(LINE_MARKER_RE, text, n, reverse=True)
    forward, method = split_response(text, n)
    if n > 1 and len(segs) > 1 and len(segs) >= len(forward):
        return segs, "reversed"
    return forward, method


def split_response(text, n):
    """Return ({position: answer_text}, method)."""
    if n == 1:
        joined = _numbered_list_answer(text)
        if joined:
            return {1: joined}, "numbered_list_answer"
    segs = _split_on(LINE_MARKER_RE, text, n)
    if segs:
        return segs, "numbered"
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) == n:
        return {k: ln for k, ln in enumerate(lines, 1)}, "lines"
    if n == 1:
        return {1: text.strip()}, "whole"
    segs = _split_on(INLINE_MARKER_RE, text, n)
    if segs:
        return segs, "inline"
    return {}, "unparsed"


# --------------------------------------------------------------------------
# Scoring and summarising
# --------------------------------------------------------------------------

RESERVED = {"items", "item_ids", "list_text", "response", "n_items", "raw_output", "usage", "timestamp"}


def score_response(rec, items, response_id, split=None):
    """Score each item. `split` = (segs, method) overrides split_response (used to realign
    renumbered gating responses)."""
    text = rec.get("response") or ""
    n = len(items)
    splitter = split_reverse if rec.get("prompt_format") == "chat_reverse" else split_response
    segs, method = split or splitter(text, n)
    meta = {k: v for k, v in rec.items()
            if k not in RESERVED and isinstance(v, (str, int, float, bool))}
    rows = []
    for pos, item in enumerate(items, 1):
        item_pos = item.get("position", pos)
        seg = segs.get(item_pos)
        answers = item.get("answers")
        matched = None
        if method == "unparsed":
            status = "unparsed"
        elif not seg:
            status = "missing"
        elif not answers:
            status = "needs_review"
        else:
            matched = matches(SUBLIST_MARKER_RE.sub(" ", seg), item["instruction"], answers)
            status = "correct" if matched else "incorrect"
        anywhere = bool(answers) and matches(text, item["instruction"], answers) is not None
        rows.append({
            "response_id": response_id, **meta,
            "n_items": n, "position": item_pos, "position_from_end": n - item_pos + 1,
            "item_id": item["id"],
            "category": item["category"], "type": item["type"],
            "instruction": item["instruction"], "status": status,
            "correct": {"correct": 1, "incorrect": 0, "missing": 0}.get(status, ""),
            "matched_answer": matched or "", "answer_text": seg or "",
            "split_method": method, "match_anywhere_in_response": int(anywhere),
        })
    return rows


def summarize(rows, key=None):
    groups = defaultdict(list)
    for r in rows:
        groups["all" if key is None else r.get(key, "")].append(r)
    out = {}
    for g, rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        counts = defaultdict(int)
        for r in rs:
            counts[r["status"]] += 1
        keyed = counts["correct"] + counts["incorrect"] + counts["missing"]
        answered = counts["correct"] + counts["incorrect"]
        attempted = len(rs) - counts["missing"] - counts["unparsed"]
        out[str(g)] = {
            "n_items": len(rs),
            "accuracy": round(counts["correct"] / keyed, 4) if keyed else None,
            "accuracy_when_answered": round(counts["correct"] / answered, 4) if answered else None,
            "answered_rate": round(attempted / len(rs), 4),
            **{s: counts[s] for s in ("correct", "incorrect", "missing", "needs_review", "unparsed")},
        }
        judged = [r for r in rs if r.get("judge_verdict")]
        if judged:
            jc = defaultdict(int)
            for r in judged:
                jc[r["judge_verdict"]] += 1
            # Provisional: needs_review items count with the judge's verdict;
            # "unclear" and failed judge calls are left out of the denominator.
            denom = keyed + jc["correct"] + jc["incorrect"]
            out[str(g)].update({
                "accuracy_incl_judge_PROVISIONAL":
                    round((counts["correct"] + jc["correct"]) / denom, 4) if denom else None,
                **{f"judge_{v}": jc[v] for v in ("correct", "incorrect", "unclear", "error")},
            })
    return out


def all_correct_rate(rows, group_by=()):
    by_resp = defaultdict(list)
    for r in rows:
        by_resp[r["response_id"]].append(r)
    groups = defaultdict(list)
    for rs in by_resp.values():
        keyed = [r for r in rs if r["status"] in ("correct", "incorrect", "missing")]
        if keyed and not any(r["status"] == "unparsed" for r in rs):
            label = " / ".join(str(rs[0].get(g, "")) for g in group_by) or "all"
            groups[label].append(all(r["status"] == "correct" for r in keyed))
    return {g: {"n_responses": len(v), "rate": round(sum(v) / len(v), 4)} for g, v in sorted(groups.items())}


def print_table(title, table):
    judged = any("accuracy_incl_judge_PROVISIONAL" in s for s in table.values())
    print(f"\n{title}")
    print(f"  {'group':<22}{'items':>7}{'acc':>8}{'acc|ans':>9}{'answered':>10}{'review':>8}{'unparsed':>10}"
          + (f"{'acc+judge*':>12}" if judged else ""))
    for g, s in table.items():
        fmt = lambda v: "-" if v is None else f"{v:.3f}"
        print(f"  {g[:22]:<22}{s['n_items']:>7}{fmt(s['accuracy']):>8}{fmt(s['accuracy_when_answered']):>9}"
              f"{fmt(s['answered_rate']):>10}{s['needs_review']:>8}{s['unparsed']:>10}"
              + (f"{fmt(s.get('accuracy_incl_judge_PROVISIONAL')):>12}" if judged else ""))


def run_judge(rows, backend, model, effort, cache_path, workers):
    """Ask an LLM judge about every needs_review row; results stay provisional."""
    from concurrent.futures import ThreadPoolExecutor
    from judge import JudgeCache, make_judge

    targets = [r for r in rows if r["status"] == "needs_review"]
    for r in rows:
        r.setdefault("judge_verdict", "")
        r.setdefault("judge_multiple_answers", "")
        r.setdefault("judge_reason", "")
        r.setdefault("judge_model", "")
        r.setdefault("manual_verdict", "")  # for the person reviewing judge verdicts
    if not targets:
        return 0, 0
    judge = make_judge(backend, model, effort)
    cache = JudgeCache(cache_path)
    label = f"{judge.backend}:{judge.model}"
    calls = 0

    def work(r):
        nonlocal calls
        key = JudgeCache.key(judge.backend, judge.model, r["instruction"], r["answer_text"])
        hit = cache.get(key)
        if hit is None:
            try:
                v = judge.judge(r["instruction"], r["answer_text"])
            except Exception as e:  # keep scoring the rest; the row is marked as a judge error
                v = {"verdict": "error", "multiple_answers": "", "reason": f"{type(e).__name__}: {e}"}
            else:
                cache.put(key, {"key": key, "judge": label, "instruction": r["instruction"],
                                "answer": r["answer_text"], **v})
            calls += 1
            hit = v
        r["judge_verdict"] = hit["verdict"]
        r["judge_multiple_answers"] = hit["multiple_answers"]
        r["judge_reason"] = hit["reason"]
        r["judge_model"] = label

    # Run one first, so a missing key or bad model id stops the run instead of
    # turning every row into a judge error.
    work(targets[0])
    if targets[0]["judge_verdict"] == "error":
        raise SystemExit(f"Judge call failed: {targets[0]['judge_reason']}")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(work, targets[1:]))
    return len(targets), calls


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("responses", type=Path, help="JSONL of model responses.")
    p.add_argument("--runs", type=Path, help="Sampler output, for response lines that only give a run number.")
    p.add_argument("--out-items", type=Path, help="CSV with one row per item per response.")
    p.add_argument("--out-summary", type=Path, help="JSON summary of accuracy by group.")
    p.add_argument("--group-by", nargs="+", default=[],
                   help="Extra response fields to summarise by (e.g. model condition).")
    p.add_argument("--quiet", action="store_true", help="Don't print the summary tables.")
    j = p.add_argument_group("LLM judge for needs_review items (verdicts are provisional)")
    j.add_argument("--judge", choices=["anthropic", "openrouter"],
                   help="Ask an LLM judge about open items with no answer key.")
    j.add_argument("--judge-model", help="Judge model (anthropic default: claude-opus-5-5; "
                                         "required for openrouter).")
    j.add_argument("--judge-effort", default="low", choices=["low", "medium", "high", "xhigh", "max"],
                   help="Effort for the anthropic judge (default: low).")
    j.add_argument("--judge-cache", type=Path, default=Path("judge_cache.jsonl"),
                   help="JSONL cache of verdicts, so rescoring doesn't repeat calls.")
    j.add_argument("--judge-workers", type=int, default=4, help="Parallel judge requests.")
    args = p.parse_args()

    runs = {r["run"]: r for r in load_jsonl(args.runs)} if args.runs else {}
    rows = []
    for idx, rec in enumerate(load_jsonl(args.responses)):
        if "items" in rec:
            items = rec["items"]
        elif "run" in rec and rec["run"] in runs:
            items = runs[rec["run"]]["items"]
        else:
            p.error(f"Response line {idx + 1} has no items and no run found in --runs.")
        rows.extend(score_response(rec, items, rec.get("response_id", idx)))

    if args.judge:
        try:
            n_judged, n_calls = run_judge(
                rows, args.judge, args.judge_model, args.judge_effort,
                args.judge_cache, args.judge_workers)
        except (ValueError, ImportError) as e:  # missing key/model or package
            p.error(str(e))
        if not args.quiet:
            print(f"Judge: {n_judged} needs_review items, {n_calls} new calls "
                  f"({n_judged - n_calls} from cache {args.judge_cache}).")

    summary = {
        "overall": summarize(rows)["all"],
        "all_items_correct_rate": all_correct_rate(rows, args.group_by),
        "by_position": summarize(rows, "position"),
        "by_n_items": summarize(rows, "n_items"),
        "by_category": summarize(rows, "category"),
        "by_type": summarize(rows, "type"),
        "by_split_method": summarize(rows, "split_method"),
    }
    for g in args.group_by:
        summary[f"by_{g}"] = summarize(rows, g)

    if args.out_items:
        args.out_items.parent.mkdir(parents=True, exist_ok=True)
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(args.out_items, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    if args.out_summary:
        args.out_summary.parent.mkdir(parents=True, exist_ok=True)
        args.out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if not args.quiet:
        print("acc = correct / items with an answer key (missing counts as wrong); "
              "acc|ans = correct / answered keyed items")
        print_table("Overall", {"all": summary["overall"]})
        print_table("By list position", summary["by_position"])
        print_table("By list length", summary["by_n_items"])
        for g in args.group_by:
            print_table(f"By {g}", summary[f"by_{g}"])
        print("\nAll keyed items correct:", json.dumps(summary["all_items_correct_rate"]))
        if args.judge:
            print("\n* acc+judge counts needs_review items by the LLM judge's verdict. It is PROVISIONAL:\n"
                  "  review the judge_verdict column in the items CSV (fill in manual_verdict) before\n"
                  "  reporting it. The headline acc column never uses the judge.")


if __name__ == "__main__":
    main()
