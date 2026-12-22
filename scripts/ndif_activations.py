"""Cache residual-stream activations on NDIF for gating lists, at the end of each instruction and answer.

Three steps (see docs/mechanistic.md, "NDIF activations"):

  select   Pick matched Ignore / Do-not-ignore lists from the gating design and write a small design file.
           Default: 60 base lists, 2 for each of the 30 gate/target position pairs, the wording rotating
           1, 2, 3 across them; each base list gets the Ignore and the Do-not-ignore list with the same
           wording number, so the two differ only in the gate line.
  (then)   Generate the responses with run_models.py on the NDIF model, which keeps the token ids, and
           score them with score_gating.py (that gives gate_followed for each list).
  trace    For each response, run one forward pass on NDIF over exactly the prompt + generated tokens and
           save the residual stream (output of the chosen decoder layers) at these positions:
             instr_end   last token of each instruction line in the prompt (16 per list, gate included)
             answer_start  the token just before an answer's first word, after its number ("7." in
                         "7. Hola"): the position that predicts the answer's first token
             answer_end  last token of each numbered answer line in the response
             prompt_end  the last prompt token, just before the model starts writing
           "Last token" is the token holding the line's last visible character. In Llama 3 that token
           often also holds the line break ("?\\n", "\\".\\n"), mostly in the prompt; in the answers the
           break is usually a token of its own. When it is, that token is saved too (instr_break /
           answer_break), so "the line is finished" can be read the same way everywhere: the break
           if there is one, else the end. has_newline in the index says which tokens hold a break.

Output of trace (--out-dir):
  <run>.npy    float16 array [n_positions, n_layers, d_model], rows in the order of index.csv
  index.csv    one row per position: run, condition, wording_id, gate_pos, target_pos, row, kind,
               item (the instruction's number; for answers, the number the model wrote), role
               (gate / target / other), token_index, token, has_newline
  meta.json    model, layers, d_model, source files
Rerunning trace skips runs whose .npy exists. load() reads everything back.

Examples:
    python scripts/ndif_activations.py select --out designs/ndif_ignore_pilot.jsonl
    python scripts/ndif_activations.py trace results/ndif_ignore_pilot.jsonl --runs designs/ndif_ignore_pilot.jsonl --out-dir results/ndif_acts/ignore_pilot
"""

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompts import build_request  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LAYERS = [0, 4, 8, 12, 16, 20, 24, 28, 31]
ANSWER_RE = re.compile(r"^\s*\**\s*(\d+)\s*[.):]")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------- select

def select(args):
    runs = load_jsonl(args.design)
    by = defaultdict(dict)
    for r in runs:
        by[r["base_list"]][r["run"].split("-", 1)[1]] = r
    pairs = defaultdict(list)
    for b in sorted(by):
        r = next(iter(by[b].values()))
        pairs[(r["gate_pos"], r["target_pos"])].append(b)
    per_pair = args.n_base // len(pairs)
    chosen = sorted(b for bs in pairs.values() for b in bs[:per_pair])
    out = []
    for i, b in enumerate(chosen):
        for w in args.wordings if args.all_wordings else [args.wordings[i % len(args.wordings)]]:
            for cond in args.conditions:
                out.append(by[b][f"{cond}_{w}"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(out)} lists ({len(chosen)} base lists, {len(args.conditions)} conditions, "
          f"{per_pair} per position pair) to {args.out}")


# ---------------------------------------------------------------- positions

def line_ends(text, start=0, end=None):
    """(line_text, index of its last visible character, index of the line break after it or None)
    for each non-empty line of text[start:end]."""
    end = len(text) if end is None else end
    out, pos = [], start
    for line in text[start:end].split("\n"):
        stripped = line.rstrip()
        if stripped.strip():
            nl = pos + len(line)
            out.append((line, pos + len(stripped) - 1, nl if nl < len(text) and text[nl] == "\n" else None))
        pos += len(line) + 1
    return out


def answer_first_char(line, last):
    """Index (in the full text) of the first character of the answer after its number ("7. Hola" -> "H"),
    skipping markdown asterisks and spaces; None if the line has nothing after the number.
    last is the index of the line's last visible character."""
    m = ANSWER_RE.match(line)
    start = last - len(line.rstrip()) + 1
    k = m.end()
    while k < len(line) and line[k] in " *\t":
        k += 1
    return start + k if k < len(line.rstrip()) else None


def token_at(offsets, c):
    for i, (a, b) in enumerate(offsets):
        if a <= c < b:
            return i
    raise ValueError(f"no token covers character {c}")


def completion_offsets(tok, ids):
    """Character span of each generated token in the decoded completion (by decoding growing prefixes)."""
    spans, prev = [], 0
    for k in range(1, len(ids) + 1):
        n = len(tok.decode(ids[:k], skip_special_tokens=True))
        spans.append((prev, max(n, prev)))
        prev = max(n, prev)
    return spans, tok.decode(ids, skip_special_tokens=True)


def positions(tok, run, rec):
    """Rows (dicts) naming each position to save, with its index in prompt + completion tokens."""
    _, msgs, _, _ = build_request(run, rec["prompt_format"])
    prompt_ids = rec["token_ids"]["prompt"]
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    if enc["input_ids"] != prompt_ids:
        raise ValueError("prompt does not tokenise to the saved prompt ids")
    role = {it["position"]: it.get("role", "other") for it in run["items"]}
    role[run["gate_pos"]], role[run["target_pos"]] = "gate", "target"
    rows = []

    def add(kind, item, idx, tokens):
        t = tokens[idx]
        rows.append({"kind": kind, "item": item, "role": role.get(item, "") if item else "",
                     "token_index": idx, "token": t, "has_newline": "\n" in t})

    def add_line(prefix, item, offsets, shift, c, nl, tokens):
        i = token_at(offsets, c)
        add(f"{prefix}_end", item, shift + i, tokens)
        if nl is not None:
            j = token_at(offsets, nl)
            if j != i:
                add(f"{prefix}_break", item, shift + j, tokens)

    ptoks = [text[a:b] for a, b in enc["offset_mapping"]]
    start = text.index(run["list_text"])
    for k, (line, c, nl) in enumerate(line_ends(text, start, start + len(run["list_text"])), 1):
        m = re.match(r"\s*(\d+)\.", line)
        add_line("instr", int(m.group(1)) if m else k, enc["offset_mapping"], 0, c, nl, ptoks)
    add("prompt_end", None, len(prompt_ids) - 1, ptoks)

    comp = rec["token_ids"]["completion"]
    spans, ctext = completion_offsets(tok, comp)
    ctoks = [ctext[a:b] for a, b in spans]
    seen = set()
    for line, c, nl in line_ends(ctext):
        m = ANSWER_RE.match(line)
        if not m or int(m.group(1)) in seen:
            continue
        seen.add(int(m.group(1)))
        item = int(m.group(1))
        first = answer_first_char(line, c)
        if first is not None:
            i0 = token_at(spans, first)
            if i0 > 0:
                add("answer_start", item, len(prompt_ids) + i0 - 1, ptoks + ctoks)
        add_line("answer", item, spans, len(prompt_ids), c, nl, ptoks + ctoks)
    return rows


# ---------------------------------------------------------------- trace

def trace_one(model, ids, idx, layers, tries=3):
    import torch
    for attempt in range(tries):
        try:
            with model.trace(ids, remote=True):
                hs = []
                for L in layers:
                    o = model.model.layers[L].output
                    h = o[0] if isinstance(o, tuple) else o
                    hs.append(h[0, idx, :])
                acts = torch.stack(hs, dim=1).save()
            return acts.float().numpy()
        except Exception as e:  # network errors, NDIF job errors
            if attempt == tries - 1:
                raise
            print(f"  retrying after {type(e).__name__}: {e}", flush=True)
            time.sleep(5 * (attempt + 1))


def trace(args):
    from judge import load_env_file
    load_env_file()
    from nnsight import CONFIG, LanguageModel
    CONFIG.APP.REMOTE_LOGGING = False

    runs = {r["run"]: r for r in load_jsonl(args.runs)}
    recs = [r for r in load_jsonl(args.responses) if "token_ids" in r and r["run"] in runs]
    if args.limit:
        recs = recs[:args.limit]
    model_ids = {r["model_id"] for r in recs}
    if len(model_ids) != 1:
        raise SystemExit(f"Expected responses from one model with token ids, found: {model_ids or 'none'}")
    model = LanguageModel(model_ids.pop())
    tok = model.tokenizer
    n_layers = len(model.model.layers)
    layers = [L for L in args.layers if 0 <= L < n_layers]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    index_path = args.out_dir / "index.csv"
    old = pd.read_csv(index_path) if index_path.exists() else pd.DataFrame()
    rows, t0 = [], time.time()
    for n, rec in enumerate(recs, 1):
        run = runs[rec["run"]]
        path = args.out_dir / f"{rec['run']}.npy"
        if path.exists() and not old.empty and (old["run"] == rec["run"]).any():
            continue
        pos = positions(tok, run, rec)
        ids = list(rec["token_ids"]["prompt"]) + list(rec["token_ids"]["completion"])
        acts = trace_one(model, ids, [p["token_index"] for p in pos], layers)
        if np.abs(acts).max() >= 6e4:
            raise SystemExit(f"{rec['run']}: activations too large for float16")
        np.save(path, acts.astype(np.float16))
        meta = {k: run[k] for k in ("run", "condition", "wording_id", "gate_pos", "target_pos", "base_list")}
        rows += [{**meta, "row": i, **p} for i, p in enumerate(pos)]
        print(f"{n}/{len(recs)} {rec['run']}: {len(pos)} positions, {time.time() - t0:.0f}s", flush=True)
        if n % 10 == 0 or n == len(recs):
            old = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
            old.to_csv(index_path, index=False)
            rows = []
    if rows:
        pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(index_path, index=False)
    (args.out_dir / "meta.json").write_text(json.dumps({
        "model_id": model.config._name_or_path, "layers": layers, "n_layers": n_layers,
        "d_model": model.config.hidden_size, "site": "output of model.model.layers[L] (residual stream)",
        "responses": str(args.responses), "runs": str(args.runs), "dtype": "float16"}, indent=2))
    print("Done:", args.out_dir)


def load(out_dir):
    """Return (index DataFrame, activations [n_rows, n_layers, d_model] float16, meta) for a trace dir.

    The index gets two extra columns: wording (the wording number, "1"-"3") and pair, which names a matched
    Ignore / Do-not-ignore pair ("<base_list>_<wording>"): a base list can be run with several wordings.
    """
    out_dir = Path(out_dir)
    idx = pd.read_csv(out_dir / "index.csv").drop_duplicates(["run", "row"], keep="last")
    meta = json.loads((out_dir / "meta.json").read_text())
    groups, parts = [], []
    for run, g in idx.groupby("run", sort=False):
        a = np.load(out_dir / f"{run}.npy")
        groups.append(g)
        parts.append(a[g["row"].to_numpy()])
    idx = pd.concat(groups, ignore_index=True)
    idx["wording"] = idx["wording_id"].str.rsplit("_", n=1).str[-1]
    idx["pair"] = idx["base_list"].astype(str) + "_" + idx["wording"]
    return idx, np.concatenate(parts), meta


def outcomes(trials_path):
    """gate_followed of each pair's Ignore list, from score_gating.py's trials CSV: DataFrame pair, gate_followed."""
    t = pd.read_csv(trials_path)
    t = t[t["condition"] == "ignore"].copy()
    t["pair"] = t["base_list"].astype(str) + "_" + t["wording_id"].astype(str).str.rsplit("_", n=1).str[-1]
    return t[["pair", "gate_followed"]]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select", help="Write a small matched design file.")
    s.add_argument("--design", type=Path, default=ROOT / "designs" / "gating.jsonl")
    s.add_argument("--n-base", type=int, default=60, help="Base lists (spread evenly over position pairs).")
    s.add_argument("--conditions", nargs="+", default=["ignore", "dont_ignore"])
    s.add_argument("--wordings", nargs="+", default=["1", "2", "3"])
    s.add_argument("--all-wordings", action="store_true",
                   help="Every wording for every base list, instead of one wording per base list in turn.")
    s.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("trace", help="Save activations for responses generated on NDIF.")
    t.add_argument("responses", type=Path, help="Responses from run_models.py on an NDIF model.")
    t.add_argument("--runs", type=Path, required=True, help="The design file the responses came from.")
    t.add_argument("--layers", type=int, nargs="+", default=DEFAULT_LAYERS)
    t.add_argument("--limit", type=int, help="Only the first N responses (for a test).")
    t.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    select(args) if args.cmd == "select" else trace(args)


if __name__ == "__main__":
    main()
