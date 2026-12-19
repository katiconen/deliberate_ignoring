"""Why does replacing self_attn's inputs during cached generation garble the text? (scripts/ndif_knockout.py runs without the cache
because of it.) Generates with the KV cache in four modes and logs, at every step, what layer 0's self_attn receives:
  read     inputs only read
  same     inputs written back unchanged: a.inputs = (args, kw)
  clone    as same, with the attention mask replaced by a copy (what ndif_knockout.py does)
  step0    clone at the first step only
  same_l0  same, at layer 0 of the first step only
  inplace  the mask edited in place (a no-op), nothing written back
  inplace_block   the mask edited in place at the first step: the last token may not attend to " Paris" (same tensor for every layer)
  inplace_block_all   the same edit at every layer
Also logged: the cache's length for layer 0 as layer 0 and layer 1 see it (layer 1 comes after layer 0 has filled it), and object ids.
Every write goes to all 32 layers (2 for --local). Two prompts of different length, so the batch is left-padded.

    python scripts/ndif_cache_probe.py            # NDIF, Llama 3.1 8B Instruct
    python scripts/ndif_cache_probe.py --local    # tiny random Llama with the same config shape, local transformers + nnsight
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

MODES = ("read", "same", "clone", "step0", "same_l0", "inplace", "inplace_block", "inplace_block_all")
N = 5


def describe(x):
    import torch
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return f"{tuple(x.shape)} {str(x.dtype).replace('torch.', '')} stride={tuple(x.stride())} sum={x.float().sum().item():.4g}"
    if isinstance(x, (tuple, list)):
        return [describe(y) for y in x]
    if isinstance(x, (bool, int, float, str)):
        return repr(x)
    name = type(x).__name__
    try:
        return f"{name}(seq_len={x.get_seq_length()})"
    except Exception:
        return name


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--local", action="store_true")
    p.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    p.add_argument("--trace", action="store_true", help="one forward pass, no generation: the same block made by replacing the mask "
                   "at every layer, in place at layer 0, in place at every layer")
    a = p.parse_args()
    import torch
    if not a.local:
        from judge import load_env_file
        load_env_file()  # before nnsight reads its config
    from nnsight import CONFIG, LanguageModel
    CONFIG.APP.REMOTE_LOGGING = False
    import ndif_steer as S
    if a.local:
        import transformers
        from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
        tok = AutoTokenizer.from_pretrained(S.MODEL, local_files_only=True)
        cfg = LlamaConfig.from_pretrained(S.MODEL, local_files_only=True)
        cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads, cfg.num_key_value_heads = 2, 128, 256, 4, 2
        cfg.head_dim = 32
        torch.manual_seed(0)
        hf = LlamaForCausalLM(cfg).eval()
        model = LanguageModel(hf, tokenizer=tok)
        print("local transformers", transformers.__version__, "attn", hf.config._attn_implementation)
        remote, nl = False, 2
    else:
        model = LanguageModel(S.MODEL)
        tok = model.tokenizer
        remote, nl = True, 32
    seqs = [tok.encode("The capital of France is Paris. The capital of France is", add_special_tokens=True),
            tok.encode("Hello there. The capital of France is Paris. The capital of France is", add_special_tokens=True)]
    W = max(map(len, seqs))
    ids = torch.tensor([[tok.eos_token_id] * (W - len(s)) + s for s in seqs])
    mask = torch.tensor([[0] * (W - len(s)) + [1] * len(s) for s in seqs])
    print("width", W, "lengths", [len(s) for s in seqs])
    paris = tok.encode(" Paris", add_special_tokens=False)[0]
    kc = torch.tensor([int((ids[i] == paris).nonzero()[0]) for i in range(2)])
    if a.trace:
        out = {}
        for how in ("none", "replace_all", "inplace_l0", "inplace_all", "none"):
            with model.trace({"input_ids": ids, "attention_mask": mask}, remote=remote):
                for L in range(nl):
                    at = model.model.layers[L].self_attn
                    args, kw = at.inputs
                    if how == "replace_all":
                        m = kw["attention_mask"].clone()
                        m[torch.arange(2, device=m.device), 0, -1, kc.to(m.device)] = False
                        at.inputs = (args, {**kw, "attention_mask": m})
                    elif how == "inplace_all" or how == "inplace_l0" and L == 0:
                        m = kw["attention_mask"]
                        m[torch.arange(2, device=m.device), 0, -1, kc.to(m.device)] = False
                lp = model.lm_head.output[:, -1].float().log_softmax(-1).cpu().save()
            print(f"{how:12s} log P(' Paris') {[round(x, 4) for x in lp[:, paris].tolist()]}  max |diff| from replace_all over the vocabulary "
                  f"{(lp - out['replace_all']).abs().max().item() if 'replace_all' in out else float('nan'):.4g}")
            out.setdefault(how, lp)
        return
    texts, lps = {}, {}
    for mode in a.modes:
        with model.generate({"input_ids": ids, "attention_mask": mask}, max_new_tokens=N, min_new_tokens=N, do_sample=False,
                            pad_token_id=tok.eos_token_id, remote=remote) as tr:
            log, lp = list().save(), list().save()
            step = 0
            for _ in tr.iter[:N]:
                for L in range(nl):
                    at = model.model.layers[L].self_attn
                    args, kw = at.inputs
                    c = kw.get("cache", kw.get("past_key_values"))
                    if L < 2 and step < 2:
                        log.append({"step": step, "layer": L, "cache_id": id(c), "mask_id": id(kw["attention_mask"]),
                                    "cache_len_layer0": c.get_seq_length(0), "kw": {k: describe(v) for k, v in kw.items()}})
                    if mode in ("same", "clone") or mode == "step0" and step == 0 or mode == "same_l0" and step == 0 and L == 0:
                        at.inputs = (args, kw) if mode in ("same", "same_l0") else (args, {**kw, "attention_mask": kw["attention_mask"].clone()})
                    if mode == "inplace" and L == 0:
                        kw["attention_mask"] &= True  # no-op, in place, no write-back
                    if mode == "inplace_block_all" and step == 0:  # the same edit at every layer: does a layer-0 edit reach the others?
                        m = kw["attention_mask"]
                        m[torch.arange(2, device=m.device), 0, -1, kc.to(m.device)] = False
                    if mode == "inplace_block" and L == 0 and step == 0:
                        m = kw["attention_mask"]  # the same tensor goes to every layer: block the last query from " Paris" in all layers
                        m[torch.arange(2, device=m.device), 0, -1, kc.to(m.device)] = False
                if step == 0:
                    lp.append(model.lm_head.output[:, -1].float().log_softmax(-1)[:, paris].cpu())
                step += 1
            out = model.generator.output.cpu().save()
        texts[mode], lps[mode] = [tok.decode(x) for x in out[:, W:].tolist()], lp[0].tolist()
        print(f"\n== {mode}: {texts[mode]}   step-0 log P(' Paris') {[round(x, 3) for x in lps[mode]]}")
        for r in log:
            print(f"  step {r['step']} layer {r['layer']} cache id {r['cache_id']} mask id {r['mask_id']} cache length (layer 0) {r['cache_len_layer0']}")
            if r["layer"] == 0:
                for k, v in r["kw"].items():
                    print("     ", k, v)
    print("\nsame text as read:", {m: texts[m] == texts["read"] for m in a.modes})

if __name__ == "__main__":
    main()
