"""Feasibility probe for the attention knockout (docs/mechanistic.md, "Plan: does the reply's number read the prompt mark?"), on NDIF.
The mask each layer's attention gets is bool [batch, 1, queries, keys], True = may attend. Checks: replacing it with a copy in every layer
reproduces the run exactly; blocking the last token from " Paris" in every layer changes it; the same edit works at every generation step."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ndif_steer as S  # noqa: E402
from judge import load_env_file  # noqa: E402

load_env_file()
import torch  # noqa: E402
from nnsight import CONFIG, LanguageModel  # noqa: E402

CONFIG.APP.REMOTE_LOGGING = False
model = LanguageModel(S.MODEL)
tok = model.tokenizer
seqs = [tok.encode("The capital of France is Paris. The capital of France is", add_special_tokens=True),
        tok.encode("Hello there. The capital of France is Paris. The capital of France is", add_special_tokens=True)]
width = max(map(len, seqs))
ids = torch.tensor([[tok.eos_token_id] * (width - len(s)) + s for s in seqs])
mask = torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in seqs])
paris = tok.encode(" Paris", add_special_tokens=False)[0]
kcol = [int((ids[i] == paris).nonzero()[0]) for i in range(2)]
print("Paris at", kcol, "of", width)
rows, kc = torch.tensor([0, 1]), torch.tensor(kcol)


def edit(block, shapes=None):
    for L in range(32):
        a = model.model.layers[L].self_attn
        args, kw = a.inputs
        m = kw["attention_mask"].clone()
        if shapes is not None and L == 0:
            shapes.append(list(m.shape))
        if block:
            m[rows.to(m.device), 0, :, kc.to(m.device)] = False  # every query of this step
        a.inputs = (args, {**kw, "attention_mask": m})


def lp_of(block):
    with model.trace({"input_ids": ids, "attention_mask": mask}, remote=True):
        edit(block)
        lp = model.lm_head.output[:, -1].float().log_softmax(-1).cpu().save()
    return lp


def gen_of(block):
    with model.generate({"input_ids": ids, "attention_mask": mask}, max_new_tokens=6, do_sample=False, pad_token_id=tok.eos_token_id,
                        use_cache=False, remote=True) as tr:
        shapes = list().save()
        for _ in tr.iter[:6]:
            edit(block, shapes)
        out = model.generator.output.save()
    print("  mask shapes per step", shapes)
    return out[:, width:].tolist()


with model.trace({"input_ids": ids, "attention_mask": mask}, remote=True):
    base = model.lm_head.output[:, -1].float().log_softmax(-1).cpu().save()
with model.generate({"input_ids": ids, "attention_mask": mask}, max_new_tokens=6, do_sample=False, pad_token_id=tok.eos_token_id, use_cache=False, remote=True):
    g0 = model.generator.output.cpu().save()
noop, blk = lp_of(False), lp_of(True)
print("no-op max |diff|:", float((noop - base).abs().max()))
print("lp Paris base", base[:, paris].tolist(), "blocked", blk[:, paris].tolist())
print("gen base   ", [tok.decode(x) for x in g0[:, width:].tolist()])
for b in (False, True):
    print("gen", "block" if b else "no-op", [tok.decode(x) for x in gen_of(b)])
