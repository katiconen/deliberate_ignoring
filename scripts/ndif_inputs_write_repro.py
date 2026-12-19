"""Minimal reproduction for NDIF: writing a module's inputs back during cached generation loses the KV cache.

Run 1 only reads every layer's self_attn inputs; run 2 writes them back unchanged (`attn.inputs = (args, kwargs)`) at every layer,
at the first step only. Locally (nnsight 0.8.2, transformers 5.17) both give the same text. On NDIF, after run 2's write the cache is
empty at step 1 (get_seq_length() == 0 instead of the prompt length) and the text is garbled.

    python scripts/ndif_inputs_write_repro.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from judge import load_env_file  # noqa: E402  (NDIF_API_KEY from .env, before nnsight reads its config)

load_env_file()
from nnsight import CONFIG, LanguageModel  # noqa: E402

CONFIG.APP.REMOTE_LOGGING = False
model = LanguageModel("meta-llama/Llama-3.1-8B-Instruct")
prompt = "The capital of France is Paris. The capital of France is"

for write in (False, True):
    with model.generate(prompt, max_new_tokens=4, min_new_tokens=4, do_sample=False, remote=True) as tr:
        seen = list().save()
        for step, _ in enumerate(tr.iter[:4]):
            for L in range(32):
                attn = model.model.layers[L].self_attn
                args, kwargs = attn.inputs
                if L == 0:
                    cache = kwargs.get("cache", kwargs.get("past_key_values"))
                    seen.append((step, cache.get_seq_length()))
                if write and step == 0:
                    attn.inputs = (args, kwargs)  # unchanged
        out = model.generator.output.save()
    print("write back" if write else "read only ", repr(model.tokenizer.decode(out[0, -4:])), "| (step, cache length seen by layer 0):", list(seen))
