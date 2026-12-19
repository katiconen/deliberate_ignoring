# Draft report for NDIF (not sent)

**Title:** Writing a module's `.inputs` during cached generation on NDIF drops the KV cache (the module gets a copy); works locally

## Summary
Writing a module's inputs back with `envoy.inputs = (args, kwargs)` during `model.generate(..., remote=True)` breaks generation on NDIF, even when
the values are unchanged. The attention layer then writes its keys/values into a copy of the `DynamicCache`, and the model's own cache stays
empty. The next step builds its mask for an empty cache, each new token attends only to itself, and the text is garbled. The same code run
locally (same nnsight version, local transformers) gives identical text with and without the write.

## Reproduction
Model `meta-llama/Llama-3.1-8B-Instruct`, client nnsight 0.8.2 (Python 3.10, Windows).

```python
from nnsight import CONFIG, LanguageModel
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
    print("write back" if write else "read only ", repr(model.tokenizer.decode(out[0, -4:])), list(seen))
```

Output on NDIF:
```
read only  ' Paris. The capital' [(0, 0), (1, 13), (2, 14), (3, 15)]
write back ' Paris Rica, ' [(0, 0), (1, 0), (2, 1), (3, 2)]
```
With the write, the cache layer 0 sees at step 1 has length 0 instead of 13. Writing at layer 0 only empties only layer 0's cache, and the
text happens to survive; writing at all layers garbles it.

**Expected:** identical output (locally, with a small random-weight Llama on transformers 5.17.0 and nnsight 0.8.2, the cache object keeps
its identity, the write is a no-op, and the text is identical).

## Related observations (same cause, we think)
1. **Every read returns new objects.** `id()` of the cache and of the attention-mask tensor read from `self_attn.inputs` differs between
   layer 0 and layer 1 of the same step (locally it is the same object for all layers).
2. **In-place edits reach only the module call where they are made.** Editing the 4D boolean mask in place at layer 0 changes layer 0 only;
   locally the same tensor is shared by all layers, so the edit reaches every layer. On NDIF, editing in place at every layer gives exactly
   the same logits as replacing the mask at every layer.
3. **A write at one layer can crash the attention kernel.** Writing `(args, kwargs)` back unchanged at layer 0 of the first step only, with a
   left-padded batch of 2, raised `RuntimeError: (*bias): last dimension must be contiguous` in `sdpa_attention_forward`
   (`torch.nn.functional.scaled_dot_product_attention`). The mask as read had stride (256, 256, 16, 1).
4. The server's `self_attn` kwargs are `hidden_states, attention_mask, position_ids, cache, use_cache, position_embeddings` (`cache`, not
   transformers 5.17's `past_key_values`), so the server's transformers differs from ours; we could not check its version.

## Workarounds we use
- Generate with `use_cache=False` when inputs must be replaced (every step is a full pass; a no-op replacement is then exact).
- Or edit input tensors in place at every module that should see the change, without writing `.inputs` back (keeps the cache; works on
  NDIF, but note the different sharing semantics locally).
