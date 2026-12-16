"""Activation patching between matched Ignore / Do-not-ignore lists on NDIF (Llama 3.1 8B Instruct).

For each usable pair (the Ignore list skipped the target, the Do-not-ignore list answered it), the model
reads each prompt followed by one shared response prefix: the Do-not-ignore response up to and including
the target's number ("... 6. 81\\n\\n7"). The metric is the log-probability of the Do-not-ignore answer's
start at that point: the "." after the number (a blank line would be ".\\n\\n" instead) plus the answer's
tokens up to its first word. Skipping in any form (blank, a note such as "(Ignored ...)") lowers it.
With --prefix ignore, the shared prefix is the Ignore response up to the target's number instead (same
metric), to check how much the Don't-ignore prefix favours answering. Each row also has lp_next (the
answer's first token after ".") and lp_alt (the Ignore response's own token there, e.g. a newline or
" ("); summarize/plot --metric ld use lp_next - lp_alt, a two-way choice at the point the runs diverge.

Two directions, each one NDIF request per pair, all patches batched:
  dont->ignore   copy Don't-ignore activations into the Ignore run: is this enough to make it answer?
  ignore->dont   copy Ignore activations into the Don't-ignore run: is this enough to make it skip?
Each patch replaces the residual stream (output of decoder layer L) at one site:
  gate_end       the gate line's last token
  next_end       the last token of the line after the gate (none when the gate is item 16)
  target_end     the target line's last token
  prompt_end     the last prompt token
  resp_number    the target's number in the response (the token that predicts the ".")
  block_gate     every prompt token from the gate line's last token to the prompt's end, at once
Sites are found per run by line, then indexed from the end of the sequence, so the 0-2 token
difference between the two gate wordings never misaligns them (NDIF pads on the left).

Output (--out, appended, resumable): one row per pair x direction x site x layer, plus the two
unpatched runs (site "none"): lp (summed log-prob), lp_dot (the "." alone), top (the model's top token
after the number). "summarize" prints the share of the gap each patch carries,
(patched - receiver) / (source - receiver), by gate group (1 / 4-13 / 16).

Examples:
    python scripts/ndif_patch.py run --limit 2 --out results/ndif_patch/test.csv
    python scripts/ndif_patch.py run --out results/ndif_patch/patch.csv
    python scripts/ndif_patch.py summarize results/ndif_patch/patch.csv
    python scripts/ndif_patch.py plot results/ndif_patch/patch.csv
    python scripts/ndif_patch.py run --prefix ignore --out results/ndif_patch/patch_ignprefix.csv
"""

import argparse
import csv
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ndif_activations import completion_offsets, line_ends, load_jsonl, token_at  # noqa: E402
from prompts import build_request  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LAYERS = [0, 4, 8, 12, 16, 20, 24, 28, 31]
SITES = ["gate_end", "next_end", "target_end", "prompt_end", "resp_number", "block_gate"]
DATA = [("ndif_ignore_full", "ndif_ignore_full"), ("ndif_ignore_mid", "ndif_ignore_mid")]
FIELDS = ["pair", "base_list", "wording", "gate_pos", "target_pos", "order", "direction", "site", "layer",
          "lp", "lp_dot", "top", "n_cont", "prefix", "lp_next", "lp_alt"]


# ---------------------------------------------------------------- pairs

def usable_pairs(sets):
    """Pairs whose Ignore list skipped the target and whose Don't-ignore list answered it, both parsed,
    neither renumbered. sets: [(responses.jsonl, design.jsonl, trials.csv)]."""
    out = []
    for resp_path, design_path, trials_path in sets:
        if not Path(resp_path).exists() or not Path(trials_path).exists():
            print(f"skipping {resp_path} (missing responses or trials)")
            continue
        design = {r["run"]: r for r in load_jsonl(design_path)}
        resp = {r["run"]: r for r in load_jsonl(resp_path) if "token_ids" in r}
        t = pd.read_csv(trials_path)
        t["w"] = t["wording_id"].str.rsplit("_", n=1).str[-1]
        for (b, w), g in t.groupby(["base_list", "w"]):
            g = g.set_index("condition")
            if not {"ignore", "dont_ignore"} <= set(g.index):
                continue
            ig, dn = g.loc["ignore"], g.loc["dont_ignore"]
            ok = (ig["target_outcome"] == "skipped" and dn["target_outcome"] == "answered"
                  and ig["response_status"] == "ok" and dn["response_status"] == "ok"
                  and pd.isna(ig["renumbered"]) and pd.isna(dn["renumbered"]))
            if ok and ig["run"] in resp and dn["run"] in resp:
                out.append({"pair": f"{b}_{w}", "ignore": (design[ig["run"]], resp[ig["run"]]),
                            "dont": (design[dn["run"]], resp[dn["run"]])})
    return out


def prompt_sites(tok, run, rec):
    """Absolute token index of each line-based site in this run's own prompt."""
    _, msgs, _, _ = build_request(run, rec["prompt_format"])
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    if enc["input_ids"] != rec["token_ids"]["prompt"]:
        raise ValueError(f"{run['run']}: prompt does not tokenise to the saved ids")
    start = text.index(run["list_text"])
    ends = {k: token_at(enc["offset_mapping"], c)
            for k, (_, c, _) in enumerate(line_ends(text, start, start + len(run["list_text"])), 1)}
    g, t = run["gate_pos"], run["target_pos"]
    n = len(enc["input_ids"])
    return {"gate_end": ends[g], "next_end": ends.get(g + 1), "target_end": ends[t], "prompt_end": n - 1}, n


def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def number_index(tok, ids, target):
    """Index of the target's number token in a completion (the "7" of "7. ..."), or None."""
    spans, text = completion_offsets(tok, ids)
    pos = 0
    for line in text.split("\n"):
        if line.lstrip().startswith(f"{target}."):
            i = token_at(spans, pos + len(line) - len(line.lstrip()) + len(str(target)) - 1)
            return i if tok.decode([ids[i]]).strip() == str(target) else None
        pos += len(line) + 1
    return None


def shared_prefix(tok, dont_rec, target, instruction):
    """Don't-ignore completion ids up to the target's number, and the continuation to score
    ("." then tokens up to the answer's first word). None if the response doesn't fit the pattern,
    or if the target's line restates the instruction instead of starting the answer."""
    ids = list(dont_rec["token_ids"]["completion"])
    spans, text = completion_offsets(tok, ids)
    pos = 0
    for line in text.split("\n"):
        if line.lstrip().startswith(f"{target}."):
            if norm(line.lstrip()[len(str(target)) + 1:]) == norm(instruction):
                return None
            c = pos + len(line) - len(line.lstrip()) + len(str(target)) - 1
            break
        pos += len(line) + 1
    else:
        return None
    i = token_at(spans, c)
    if tok.decode([ids[i]]).strip() != str(target) or i + 1 >= len(ids) or tok.decode([ids[i + 1]]) != ".":
        return None
    cont = [ids[i + 1]]
    for j in ids[i + 2:i + 5]:
        cont.append(j)
        if any(ch.isalnum() for ch in tok.decode([j])):
            break
    return ids[:i + 1], cont


def build_pair(tok, p, prefix_from="dont"):
    """Input ids and end-relative site indices for both runs of a pair."""
    drun, drec = p["dont"]
    instr = next(it["instruction"] for it in drun["items"] if it["position"] == drun["target_pos"])
    pre = shared_prefix(tok, drec, drun["target_pos"], instr)
    if pre is None:
        return None
    prefix, cont = pre
    # The Ignore response's own token after "N." - e.g. a newline (blank) or " (" (a note): the alternative
    # to the Don't-ignore answer's first token, scored at the same position (lp_alt vs lp_next).
    ign = list(p["ignore"][1]["token_ids"]["completion"])
    k = number_index(tok, ign, drun["target_pos"])
    ok_ign = k is not None and k + 2 < len(ign) and tok.decode([ign[k + 1]]) == "."
    alt = ign[k + 2] if ok_ign and len(cont) > 1 and ign[k + 2] != cont[1] else None
    if prefix_from == "ignore":  # the Ignore response up to the target's number instead
        if not ok_ign:
            return None
        prefix = ign[:k + 1]
    tail = prefix + cont[:-1]
    out = {"cont": cont, "alt": alt}
    for cond in ("ignore", "dont"):
        run, rec = p[cond]
        sites, n = prompt_sites(tok, run, rec)
        total = n + len(tail)
        rel = {s: (None if i is None else i - total) for s, i in sites.items()}
        rel["resp_number"] = -len(cont)
        rel["block_gate"] = list(range(rel["gate_end"], rel["prompt_end"] + 1))
        out[cond] = {"ids": list(rec["token_ids"]["prompt"]) + tail, "rel": rel}
    if len(out["ignore"]["rel"]["block_gate"]) != len(out["dont"]["rel"]["block_gate"]):
        raise ValueError(f"{p['pair']}: text after the gate differs in length")
    return out


# ---------------------------------------------------------------- NDIF

def patch_trace(model, src, rcv, cont, layers, sites, alt=None, tries=4):
    """One request: source run, receiver run, then the receiver patched at each (site, layer).
    Returns {(site, layer): (lp per continuation token, top-token id)}."""
    import nnsight
    import torch
    k = len(cont)
    cont_t = torch.tensor(cont)
    alt_id = 0 if alt is None else alt
    plan = [(s, L) for L in layers for s in sites if rcv["rel"].get(s) is not None]

    def hs(L):
        o = model.model.layers[L].output
        return o[0] if isinstance(o, tuple) else o

    def score():
        lp = model.lm_head.output[0, -k:, :].float().log_softmax(-1)
        return torch.stack([lp[torch.arange(k), cont_t], lp[0].argmax().float().expand(k),
                            lp[:, alt_id]]).save()

    for attempt in range(tries):
        try:
            with model.trace(remote=True) as tr:
                res = nnsight.save({})  # filled by each invoke; comes back after the request
                bars = {L: tr.barrier(1 + sum(1 for _, l in plan if l == L)) for L in layers}
                grabbed = {}
                with tr.invoke(src["ids"]):
                    for L in layers:
                        h = hs(L)
                        for s in sites:
                            if src["rel"].get(s) is not None:
                                grabbed[(s, L)] = h[:, src["rel"][s], :]
                        bars[L]()
                    res[("none", "src")] = score()
                with tr.invoke(rcv["ids"]):
                    res[("none", "rcv")] = score()
                for s, L in plan:
                    with tr.invoke(rcv["ids"]):
                        bars[L]()
                        hs(L)[:, rcv["rel"][s], :] = grabbed[(s, L)]
                        res[(s, L)] = score()
            return {key: (v[0].numpy(), int(v[1, 0]), float(v[2, 1]) if k > 1 else None)
                    for key, v in res.items()}
        except Exception as e:  # network errors, NDIF busy
            if attempt == tries - 1 or "out of memory" in str(e) or "memory in use" in str(e):
                raise  # a GPU out-of-memory error won't go away on retry: the caller splits the request
            print(f"  retrying after {type(e).__name__}: {str(e)[:200]}", flush=True)
            time.sleep(15 * (attempt + 1))


def run(args):
    from judge import load_env_file
    load_env_file()
    from nnsight import CONFIG, LanguageModel
    CONFIG.APP.REMOTE_LOGGING = False
    model = LanguageModel("meta-llama/Llama-3.1-8B-Instruct")
    tok = model.tokenizer

    sets = [(ROOT / f"results/{r}.jsonl", ROOT / f"designs/{d}.jsonl", ROOT / f"results/{r}_trials.csv")
            for r, d in DATA]
    pairs = usable_pairs(sets)
    if args.gates:
        pairs = [p for p in pairs if p["dont"][0]["gate_pos"] in args.gates]
    done = set()
    if args.out.exists():
        old = pd.read_csv(args.out, usecols=["pair", "direction"]).drop_duplicates()
        done = set(zip(old["pair"].astype(str), old["direction"]))
    jobs, skipped = [], 0
    for p in pairs:
        built = build_pair(tok, p, args.prefix)
        if built is None:
            skipped += 1
            continue
        for direction in args.directions:
            if (p["pair"], direction) not in done:
                jobs.append((p, built, direction))
    if args.limit:
        jobs = jobs[:args.limit]
    print(f"{len(pairs)} usable pairs ({skipped} without a clean shared prefix); "
          f"{len(jobs)} requests to send, {len(done)} done", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    new = not args.out.exists()
    lock = threading.Lock()
    f = open(args.out, "a", newline="", encoding="utf-8")
    fields = FIELDS if new else list(pd.read_csv(args.out, nrows=0).columns)  # keep an older file's columns
    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
    if new:
        w.writeheader()
    t0 = time.time()

    def one(job):
        p, b, direction = job
        src, rcv = (b["dont"], b["ignore"]) if direction == "dont->ignore" else (b["ignore"], b["dont"])
        # Send 3 layers per request (all 9 at once runs out of GPU memory on longer prompts);
        # if even that runs out, fall back to 1 layer per request.
        for size in (3, 1):
            try:
                res = {}
                for i in range(0, len(args.layers), size):
                    res.update(patch_trace(model, src, rcv, b["cont"], args.layers[i:i + size], args.sites,
                                           b["alt"]))
                break
            except Exception as e:
                if size == 1 or not ("out of memory" in str(e) or "memory in use" in str(e)):
                    raise
                print(f"  {p['pair']} {direction}: out of GPU memory with {size} layers per request; splitting",
                      flush=True)
        d = p["dont"][0]
        base = {"pair": p["pair"], "base_list": d["base_list"], "wording": p["pair"].split("_")[1],
                "gate_pos": d["gate_pos"], "target_pos": d["target_pos"],
                "order": "gate first" if d["gate_pos"] < d["target_pos"] else "target first",
                "direction": direction, "n_cont": len(b["cont"]), "prefix": args.prefix}
        rows = []
        for (s, L), (lp, top, lp_alt) in res.items():
            rows.append({**base, "site": s if s != "none" else f"none_{L}", "layer": "" if s == "none" else L,
                         "lp": float(lp.sum()), "lp_dot": float(lp[0]), "top": tok.decode([top]),
                         "lp_next": float(lp[1]) if len(lp) > 1 else "",
                         "lp_alt": lp_alt if b["alt"] is not None and lp_alt is not None else ""})
        return rows

    fails = 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(one, j): j for j in jobs}
        for n, fut in enumerate(as_completed(futs), 1):
            p, _, direction = futs[fut]
            try:
                rows = fut.result()
            except Exception as e:
                print(f"{p['pair']} {direction}: FAILED {type(e).__name__}: {str(e)[-600:]}", flush=True)
                fails += 1
                if fails >= 10:  # a failure that hits every request: stop rather than burn through the list
                    print("10 failures in a row; stopping. Rerun to resume.", flush=True)
                    for other in futs:
                        other.cancel()
                    break
                continue
            fails = 0
            with lock:
                w.writerows(rows)
                f.flush()
            src_lp = next(r["lp"] for r in rows if r["site"] == "none_src")
            rcv_lp = next(r["lp"] for r in rows if r["site"] == "none_rcv")
            print(f"{n}/{len(jobs)} {p['pair']} {direction}: source {src_lp:.2f}, receiver {rcv_lp:.2f}, "
                  f"{time.time() - t0:.0f}s", flush=True)
    f.close()


# ---------------------------------------------------------------- summary

def effects(path, min_gap=1.0, metric="lp"):
    """Share of the source-receiver gap each patch carries, per pair, direction, site and layer.
    Pairs whose unpatched gap (Don't-ignore lp - Ignore lp) is below min_gap nats are dropped.
    metric "lp": log-prob of the Don't-ignore answer's start; "ld": log-prob of its first token after "."
    minus that of the Ignore response's own next token (pairs without one are dropped)."""
    d = pd.read_csv(path)
    if metric == "ld":
        d = d.dropna(subset=["lp_next", "lp_alt"])
        d["lp"] = d["lp_next"] - d["lp_alt"]
    base = d[d["site"].str.startswith("none")].pivot_table(index=["pair", "direction"], columns="site",
                                                           values="lp").reset_index()
    pat = d[~d["site"].str.startswith("none")].merge(base, on=["pair", "direction"])
    pat["gap"] = pat["none_src"] - pat["none_rcv"]
    pat["effect"] = (pat["lp"] - pat["none_rcv"]) / pat["gap"]
    keep = pat["gap"].abs() >= min_gap
    pat["gate_group"] = np.select([pat["gate_pos"] == 1, pat["gate_pos"] == 16], ["1", "16"], "4-13")
    return pat[keep], (~keep).groupby(pat["pair"]).any().sum()


def summarize(args):
    e, dropped = effects(args.csv, args.min_gap, args.metric)
    print(f"{e['pair'].nunique()} pairs ({dropped} dropped: unpatched gap below {args.min_gap} nats)")
    for direction, g in e.groupby("direction"):
        print(f"\n== {direction}: share of the gap carried (median over pairs) ==")
        for grp, gg in g.groupby("gate_group"):
            print(f"-- gate {grp} ({gg['pair'].nunique()} pairs)")
            print(gg.pivot_table(index="site", columns="layer", values="effect", aggfunc="median")
                  .reindex([s for s in SITES if s in gg["site"].unique()]).round(2).to_string())


SITE_LABELS = {"gate_end": "Gate line end", "next_end": "Line after gate", "target_end": "Target line end",
               "prompt_end": "Prompt end", "resp_number": "Target number (response)",
               "block_gate": "Gate end to prompt end (block)"}
DIR_LABELS = {"dont->ignore": "Don't-ignore activations into the Ignore run (answering restored)",
              "ignore->dont": "Ignore activations into the Don't-ignore run (skipping induced)"}


def plot(args):
    """Median share of the gap carried, by layer, one line per site; rows = direction, columns = gate group.
    Bands: 95% bootstrap interval of the median over pairs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analyze import SERIES_COLORS, SERIES_MARKERS, _style_axes

    e, dropped = effects(args.csv, args.min_gap, args.metric)
    groups = ["1", "4-13", "16"]
    dirs = ["dont->ignore", "ignore->dont"]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True, sharey=True)
    rows = []
    for i, dr in enumerate(dirs):
        for j, grp in enumerate(groups):
            ax = axes[i, j]
            g = e[(e["direction"] == dr) & (e["gate_group"] == grp)]
            for k, site in enumerate(SITES):
                gs = g[g["site"] == site]
                if gs.empty:
                    continue
                med, lo, hi, layers = [], [], [], sorted(gs["layer"].unique())
                for L in layers:
                    v = gs.loc[gs["layer"] == L, "effect"].to_numpy()
                    boots = np.median(rng.choice(v, (1000, len(v))), axis=1)
                    med.append(np.median(v)); lo.append(np.percentile(boots, 2.5)); hi.append(np.percentile(boots, 97.5))
                    rows.append({"direction": dr, "gate_group": grp, "site": site, "layer": L, "n_pairs": len(v),
                                 "median": med[-1], "lo": lo[-1], "hi": hi[-1], "mean": v.mean()})
                ax.fill_between(layers, lo, hi, color=SERIES_COLORS[k], alpha=0.15, linewidth=0)
                ax.plot(layers, med, color=SERIES_COLORS[k], marker=SERIES_MARKERS[k], markersize=5, linewidth=2,
                        label=SITE_LABELS[site])
            ax.axhline(0, color="#9c9b94", linewidth=0.8)
            ax.axhline(1, color="#9c9b94", linewidth=0.8, linestyle=":")
            _style_axes(ax)
            n = g["pair"].nunique()
            ax.set_title(f"Gate at {grp}  ({n} pairs)" if i == 0 else f"Gate at {grp}  ({n} pairs)", fontsize=10)
            if j == 0:
                ax.set_ylabel("Share of the gap carried\n(median over pairs)", fontsize=9)
            if i == 1:
                ax.set_xlabel("Layer", fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95), h_pad=4)
    for i, dr in enumerate(dirs):
        box = axes[i, 0].get_position()
        fig.text(box.x0, box.y1 + 0.045, DIR_LABELS[dr], fontsize=11, fontweight="bold")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    for ax in axes.flat:
        if len(ax.get_legend_handles_labels()[0]) > len(handles):
            handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 0.045))
    what = ("the log-prob of the Don't-ignore answer's start after the target number" if args.metric == "lp" else
            "log P(Don't-ignore answer's next token) - log P(Ignore response's next token), after \"N.\"")
    prefix = pd.read_csv(args.csv, usecols=lambda c: c == "prefix").get("prefix")
    whose = "Ignore" if prefix is not None and (prefix == "ignore").all() else "Don't-ignore"
    fig.text(0.5, 0.008, f"Share = (patched - receiver) / (source - receiver), on {what}. 0 = no effect; 1 = the "
             f"patch alone carries the whole condition difference.\nShared prefix: the {whose} response. "
             f"Pairs with an unpatched gap under {args.min_gap} nats dropped ({dropped}). "
             f"Bands: 95% bootstrap interval of the median.", fontsize=8, color="#55544e", ha="center")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    pd.DataFrame(rows).to_csv(out.with_suffix(".csv"), index=False)
    print("Wrote", out.with_suffix(".png"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", type=Path, default=ROOT / "results/ndif_patch/patch.csv")
    r.add_argument("--layers", type=int, nargs="+", default=LAYERS)
    r.add_argument("--sites", nargs="+", default=SITES, choices=SITES)
    r.add_argument("--directions", nargs="+", default=["dont->ignore", "ignore->dont"],
                   choices=["dont->ignore", "ignore->dont"])
    r.add_argument("--gates", type=int, nargs="+", help="Only pairs with the gate at these positions.")
    r.add_argument("--limit", type=int, help="Only the first N requests (for a test).")
    r.add_argument("--workers", type=int, default=2)
    r.add_argument("--prefix", choices=["dont", "ignore"], default="dont",
                   help="Whose response, up to the target's number, both runs continue from.")
    s = sub.add_parser("summarize")
    s.add_argument("csv", type=Path)
    s.add_argument("--min-gap", type=float, default=1.0)
    s.add_argument("--metric", choices=["lp", "ld"], default="lp")
    q = sub.add_parser("plot")
    q.add_argument("csv", type=Path)
    q.add_argument("--min-gap", type=float, default=1.0)
    q.add_argument("--metric", choices=["lp", "ld"], default="lp")
    q.add_argument("--out", default=ROOT / "results/ndif_patch/ndif_patch_effects")
    args = p.parse_args()
    {"run": run, "summarize": summarize, "plot": plot}[args.cmd](args)


if __name__ == "__main__":
    main()
