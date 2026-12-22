"""Send the lists in a design file to models and save their responses.

Models come from configs/models.json. Each response is one JSONL line with the
run id, model details and the response text, ready for
    python scripts/score_responses.py <responses> --runs <design> --group-by model_key prompt_format
The run can be stopped and restarted: lists already answered are skipped.
Failed requests go to a separate errors file and are retried on the next run.

API keys are read from the environment or the project's .env file:
  OPENROUTER_API_KEY  for backend "openrouter"
  HF_TOKEN            for backends "hf_router" and "hf_local" (and Llama licence access)
  NDIF_API_KEY        for backend "ndif" (needs nnsight >= 0.8)
  ANTHROPIC_API_KEY   for backend "anthropic"

--batch sends backend "anthropic" models through the Message Batches API (half price, usually
done within an hour). Batch ids are saved next to --out as <out>.batches.json, so rerunning the
same command after an interruption collects the results instead of sending the requests again.

Examples:
    python scripts/run_models.py --design designs/main.jsonl --dry-run
    python scripts/run_models.py --design designs/main.jsonl --models or-llama-3.1-8b-instruct \
        --limit-per-length 5 --out results/pilot.jsonl
"""

import argparse
import json
import os
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from judge import load_env_file
from prompts import PROMPT_VERSIONS, PV_FORMATS, build_request, response_text

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "models.json"
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524}


class APIError(Exception):
    pass


# --------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------

class OpenAICompatBackend:
    """Any server with OpenAI-style /chat/completions and /completions routes."""

    def __init__(self, cfg, base_url, key_env, extra_body=None, model_suffix=""):
        import requests
        key = os.environ.get(key_env)
        if not key:
            raise ValueError(f"Set {key_env} (in the environment or .env) to use model {cfg['key']}.")
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        self.base_url = base_url.rstrip("/")
        self.model = cfg["model_id"] + model_suffix
        # Per-model request fields from the config (e.g. {"reasoning": {"enabled": false}}).
        self.extra_body = {**(extra_body or {}), **cfg.get("request", {})}
        # Models that do not accept temperature / seed (sampling then uses the provider's default).
        self.send_sampling = cfg.get("sampling_params", True)

    def _post(self, path, body, retries=6):
        for attempt in range(retries + 1):
            try:
                r = self.session.post(self.base_url + path, json=body, timeout=180)
            except Exception as e:  # connection errors are worth retrying
                if attempt == retries:
                    raise APIError(f"connection error: {e}")
                time.sleep(min(60, 2 ** attempt))
                continue
            if r.status_code in RETRY_STATUS and attempt < retries:
                wait = r.headers.get("retry-after")
                time.sleep(float(wait) if wait and wait.replace(".", "").isdigit() else min(60, 2 ** attempt))
                continue
            if r.status_code >= 400:
                raise APIError(f"HTTP {r.status_code}: {r.text[:500]}")
            data = r.json()
            if data.get("error"):
                raise APIError(f"API error: {json.dumps(data['error'])[:500]}")
            return data
        raise APIError("retries exhausted")

    def generate(self, kind, payload, stop, max_tokens, temperature, seed):
        body = {"model": self.model, "max_tokens": max_tokens, **self.extra_body}
        if self.send_sampling:
            body["temperature"] = temperature
        if seed is not None and self.send_sampling:
            body["seed"] = seed
        if stop:
            body["stop"] = stop
        if kind == "chat":
            body["messages"] = payload
            data = self._post("/chat/completions", body)
            choice = data["choices"][0]
            text = (choice.get("message") or {}).get("content") or ""
        else:
            body["prompt"] = payload
            data = self._post("/completions", body)
            choice = data["choices"][0]
            text = choice.get("text") or ""
        return {"text": text, "finish_reason": choice.get("finish_reason"),
                "usage": data.get("usage"), "served_by": data.get("provider") or data.get("model")}


class LocalHFBackend:
    """Runs a model on this machine with transformers (greedy decoding by default)."""

    def __init__(self, cfg):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        token = os.environ.get("HF_TOKEN")
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(cfg["model_id"], token=token)
        self.model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], token=token, dtype=dtype)
        self.model.to(self.device).eval()
        self.lock = threading.Lock()

    def generate(self, kind, payload, stop, max_tokens, temperature, seed):
        torch = self.torch
        if kind == "chat":
            enc = self.tok.apply_chat_template(payload, add_generation_prompt=True,
                                               return_tensors="pt", return_dict=True)
        else:
            enc = self.tok(payload, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items()}
        n_prompt = enc["input_ids"].shape[1]
        sampling = {"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False}
        with self.lock, torch.no_grad():
            if seed is not None:
                torch.manual_seed(seed)
            out = self.model.generate(**enc, max_new_tokens=max_tokens, pad_token_id=self.tok.eos_token_id,
                                      stop_strings=stop or None, tokenizer=self.tok, **sampling)
        new = out[0, n_prompt:]
        text = self.tok.decode(new, skip_special_tokens=True)
        finish = "length" if len(new) >= max_tokens else "stop"
        for s in stop or []:  # generate() stops after a stop string; drop it like the APIs do
            if s in text:
                text, finish = text[:text.index(s)], "stop"
        return {"text": text, "finish_reason": finish, "served_by": "local",
                "usage": {"prompt_tokens": n_prompt, "completion_tokens": int(len(new))}}


class NDIFBackend:
    """Runs a model remotely on NDIF (ndif.us) through nnsight, greedy by default.

    This is the same forward pass you would trace for activations, so behaviour
    measured here can be paired with activations from the same setup. The prompt
    is tokenised here: chat prompts use the model's own chat template (the default
    Llama 3.x template adds a "Cutting Knowledge Date" system block; pass
    "chat_template_kwargs" in the model config to change it). NDIF generates up to
    max_tokens and stop strings are applied here, which gives the same text as
    stopping early under greedy decoding.

    Jobs are submitted one at a time (nnsight tracing is not thread-safe) and
    polled over HTTPS in parallel; the websocket ("blocking") mode is not used.
    """

    POLL_S = 0.5
    TIMEOUT_S = 900

    def __init__(self, cfg):
        from nnsight import CONFIG, LanguageModel
        CONFIG.APP.REMOTE_LOGGING = False
        if not os.environ.get("NDIF_API_KEY"):
            raise ValueError("NDIF_API_KEY is not set (add it to .env).")
        self.model = LanguageModel(cfg["model_id"])  # meta weights only: config and tokenizer
        self.tok = self.model.tokenizer
        self.template_kwargs = cfg.get("chat_template_kwargs", {})
        self.lock = threading.Lock()

    def generate(self, kind, payload, stop, max_tokens, temperature, seed):
        if kind == "chat":
            ids = self.tok.apply_chat_template(payload, add_generation_prompt=True, tokenize=True,
                                               return_dict=True, **self.template_kwargs)["input_ids"]
        elif kind == "chat_prefill":  # (messages, start of the reply)
            messages, prefill = payload
            ids = list(self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                    return_dict=True, **self.template_kwargs)["input_ids"])
            ids += self.tok(prefill, add_special_tokens=False)["input_ids"]
        else:
            ids = self.tok(payload)["input_ids"]
        ids = list(ids)
        sampling = {"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False}
        # nnsight serialises the variables used inside the traced block, so use plain
        # locals there: referencing self would try to pickle the lock.
        model, pad = self.model, self.tok.eos_token_id
        try:
            with self.lock:
                with model.generate(ids, max_new_tokens=max_tokens, remote=True, blocking=False,
                                    pad_token_id=pad, **sampling) as tracer:
                    out = model.generator.output.save()
                job = tracer.backend
            t0, res = time.time(), None
            while res is None:
                if time.time() - t0 > self.TIMEOUT_S:
                    raise APIError(f"NDIF job {job.job_id} timed out after {self.TIMEOUT_S}s")
                time.sleep(self.POLL_S)
                res = job()
        except APIError:
            raise
        except Exception as e:  # network errors, NDIF job errors, model not running
            raise APIError(f"NDIF: {type(e).__name__}: {e}") from e
        seq = (res["out"] if isinstance(res, dict) else res)[0].tolist()
        if seq[:len(ids)] != ids:
            raise APIError("NDIF output does not start with the prompt tokens")
        new = seq[len(ids):]
        text = self.tok.decode(new, skip_special_tokens=True)
        finish = "length" if len(new) >= max_tokens else "stop"
        cut = [text.index(s) for s in stop or [] if s in text]
        if cut:
            text, finish = text[:min(cut)], "stop"
        # Token ids are kept so activations can later be traced on exactly these tokens.
        return {"text": text, "finish_reason": finish, "served_by": f"ndif:{job.job_id}",
                "usage": {"prompt_tokens": len(ids), "completion_tokens": len(new)},
                "token_ids": {"prompt": ids, "completion": new}}


class AnthropicBackend:
    """Claude through the Anthropic API. The config's "request" fields go into every request
    (e.g. {"thinking": {"type": "disabled"}}); "price" is [input, output] in $ per million tokens,
    used to estimate the cost."""

    FINISH = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length"}

    def __init__(self, cfg):
        import anthropic
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise ValueError(f"Set ANTHROPIC_API_KEY (in the environment or .env) to use model {cfg['key']}.")
        self.cfg = cfg
        self.client = anthropic.Anthropic(max_retries=6, timeout=180)

    def params(self, kind, payload, stop, max_tokens, temperature):
        if kind != "chat":
            raise ValueError("The Anthropic API has no raw completion route; use the chat format.")
        out = {"model": self.cfg["model_id"], "max_tokens": max_tokens, "messages": payload,
               **self.cfg.get("request", {})}
        if self.cfg.get("sampling_params", True):
            out["temperature"] = temperature
        if stop:
            out["stop_sequences"] = stop
        return out

    def parse(self, msg, batch=False):
        u = msg.usage
        price_in, price_out = self.cfg.get("price", (0, 0))
        cost = (u.input_tokens * price_in + u.output_tokens * price_out) / 1e6 * (0.5 if batch else 1)
        return {"text": "".join(b.text for b in msg.content if b.type == "text"),
                "finish_reason": self.FINISH.get(msg.stop_reason, msg.stop_reason),
                "served_by": "Anthropic (batch)" if batch else "Anthropic",
                "usage": {"prompt_tokens": u.input_tokens, "completion_tokens": u.output_tokens, "cost": cost,
                          "content_types": [b.type for b in msg.content]}}

    def generate(self, kind, payload, stop, max_tokens, temperature, seed):
        return self.parse(self.client.messages.create(**self.params(kind, payload, stop, max_tokens, temperature)))


def make_backend(cfg):
    backend = cfg["backend"]
    if backend == "anthropic":
        return AnthropicBackend(cfg)
    if backend == "openrouter":
        extra = {"usage": {"include": True}}  # adds the request's cost to usage
        if cfg.get("provider"):
            extra["provider"] = {"order": [cfg["provider"]], "allow_fallbacks": False}
        return OpenAICompatBackend(cfg, "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", extra)
    if backend == "hf_router":
        suffix = f":{cfg['provider']}" if cfg.get("provider") else ""
        return OpenAICompatBackend(cfg, "https://router.huggingface.co/v1", "HF_TOKEN", model_suffix=suffix)
    if backend == "openai_compat":
        return OpenAICompatBackend(cfg, cfg["base_url"], cfg.get("key_env", "OPENAI_API_KEY"))
    if backend == "hf_local":
        return LocalHFBackend(cfg)
    if backend == "ndif":
        return NDIFBackend(cfg)
    raise ValueError(f"Unknown backend {backend!r} for model {cfg['key']}")


# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------

def load_jsonl(path):
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def job_key(run_id, model_key, fmt, rep, version=None):
    return (run_id, model_key, fmt, rep, version or PROMPT_VERSIONS[fmt])


def select_runs(design, lengths, limit_per_length):
    runs = [r for r in design if not lengths or r["n_items"] in lengths]
    if limit_per_length:
        seen = Counter()
        kept = []
        for r in runs:
            if seen[r["n_items"]] < limit_per_length:
                kept.append(r)
                seen[r["n_items"]] += 1
        runs = kept
    return runs


def base_meta(m, fmt, run_id, rep, temperature):
    return {"run": run_id, "rep": rep, "model_key": m["key"], "model_id": m["model_id"],
            "backend": m["backend"], "family": m.get("family"), "size_b": m.get("size_b"),
            "variant": m.get("variant"), "label": m.get("label"), "prompt_format": fmt,
            "prompt_version": PROMPT_VERSIONS[fmt],
            "temperature": temperature if m.get("sampling_params", True) else None,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def response_record(meta, fmt, out, latency):
    return {**meta, "provider": out.get("served_by"), "finish_reason": out.get("finish_reason"),
            "latency_s": latency, "response": response_text(fmt, out["text"]), "raw_output": out["text"],
            "usage": out.get("usage") or {}, **({"token_ids": out["token_ids"]} if out.get("token_ids") else {})}


def append_jsonl(path, recs):
    with open(path, "a", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)


def run_batches(plan, args, errors_path, done, poll_s=30):
    """Submit one Message Batch per model and format, then wait for and save the results."""
    state_path = args.out.with_name(args.out.stem + ".batches.json")
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else []

    def save():
        state_path.write_text(json.dumps(state), encoding="utf-8")

    backends = {m["key"]: make_backend(m) for m, _, _ in plan}
    models = {m["key"]: m for m, _, _ in plan}
    for m, fmt, todo in plan:
        # Requests already in a batch that has not been collected are not sent again.
        pending = {tuple(j) for b in state if b["model_key"] == m["key"] and b["format"] == fmt
                   for j in b["jobs"]}
        todo = [(run, rep) for run, rep in todo if (run["run"], rep) not in pending]
        if not todo:
            continue
        reqs = [{"custom_id": f"r{i}", "params": backends[m["key"]].params(*build_request(run, fmt), args.temperature)}
                for i, (run, _) in enumerate(todo)]
        batch = backends[m["key"]].client.messages.batches.create(requests=reqs)
        state.append({"id": batch.id, "model_key": m["key"], "format": fmt, "temperature": args.temperature,
                      "jobs": [[run["run"], rep] for run, rep in todo]})
        save()
        print(f"Submitted {m['key']} ({fmt}): {len(todo)} requests, batch {batch.id}", flush=True)

    waiting = [b for b in state if b["model_key"] in models]
    while waiting:
        for b in list(waiting):
            m, backend, fmt = models[b["model_key"]], backends[b["model_key"]], b["format"]
            if backend.client.messages.batches.retrieve(b["id"]).processing_status != "ended":
                continue
            ok, bad = [], []
            for res in backend.client.messages.batches.results(b["id"]):
                run_id, rep = b["jobs"][int(res.custom_id[1:])]
                if job_key(run_id, m["key"], fmt, rep) in done:
                    continue
                meta = base_meta(m, fmt, run_id, rep, b["temperature"])
                if res.result.type == "succeeded":
                    ok.append(response_record(meta, fmt, backend.parse(res.result.message, batch=True), None))
                else:
                    err = getattr(res.result, "error", None)
                    bad.append({**meta, "error": f"batch {res.result.type}: {err}"})
            append_jsonl(args.out, ok)
            if bad:
                append_jsonl(errors_path, bad)
            waiting.remove(b)
            state.remove(b)
            save()
            print(f"Done {m['key']} ({fmt}): {len(ok)} ok, {len(bad)} errors, "
                  f"{sum(r['usage']['prompt_tokens'] for r in ok):,} prompt + "
                  f"{sum(r['usage']['completion_tokens'] for r in ok):,} completion tokens, "
                  f"estimated cost ${sum(r['usage']['cost'] for r in ok):.4f}", flush=True)
            if bad:
                print(f"  Errors are in {errors_path}; rerun the same command to retry them.")
        if waiting:
            time.sleep(poll_s)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--design", type=Path, required=True, help="Design JSONL from make_design.py.")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Model registry JSON.")
    p.add_argument("--models", nargs="+", help="Model keys to run (default: all enabled models).")
    p.add_argument("--formats", nargs="+", choices=["chat", "chat_reverse", "chat_bullets", "chat_letters", "chat_lookup", "completion", "completion_gated", *PV_FORMATS],
                   help="Only these prompt formats (default: each model's own list).")
    p.add_argument("--lengths", type=int, nargs="+", help="Only lists of these lengths.")
    p.add_argument("--limit-per-length", type=int, help="Only the first N lists of each length (pilots).")
    p.add_argument("--reps", type=int, default=1, help="Repeats of each list (useful with --temperature > 0).")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0, help="Sampling seed sent to providers that accept one.")
    p.add_argument("--workers", type=int, default=8, help="Parallel requests per API model.")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "responses.jsonl")
    p.add_argument("--batch", action="store_true", help="Anthropic models only: use the Message Batches API.")
    p.add_argument("--dry-run", action="store_true", help="Show what would be sent, and token estimates.")
    args = p.parse_args()

    load_env_file()
    config = json.loads(args.config.read_text(encoding="utf-8"))["models"]
    by_key = {m["key"]: m for m in config}
    if args.models:
        unknown = [k for k in args.models if k not in by_key]
        if unknown:
            p.error(f"Unknown model keys: {unknown}. Known: {sorted(by_key)}")
        models = [by_key[k] for k in args.models]
    else:
        models = [m for m in config if m.get("enabled", True)]

    if args.batch and any(m["backend"] != "anthropic" for m in models):
        p.error("--batch works only with models whose backend is \"anthropic\".")

    design = load_jsonl(args.design)
    runs = select_runs(design, args.lengths, args.limit_per_length)
    errors_path = args.out.with_name(args.out.stem + ".errors.jsonl")
    done = {job_key(r["run"], r["model_key"], r["prompt_format"], r.get("rep", 0), r.get("prompt_version"))
            for r in load_jsonl(args.out)}

    plan = []
    for m in models:
        # chat_reverse works with any chat model but only runs when named with --formats.
        named = ["chat_reverse"] if "chat" in m["formats"] and "chat_reverse" in (args.formats or []) else []
        # chat_bullets and chat_letters (bulleted, lettered reply) and chat_lookup work with any chat model but only run when named with --formats.
        named += [f for f in ("chat_bullets", "chat_letters", "chat_lookup") if "chat" in m["formats"] and f in (args.formats or [])]
        # completion_gated works with any completion model but only runs when named with --formats.
        named += ["completion_gated"] if "completion" in m["formats"] and "completion_gated" in (args.formats or []) else []
        # pv_* (prompt-variant test) work with chat models run on NDIF, only when named with --formats.
        named += [f for f in PV_FORMATS if "chat" in m["formats"] and m["backend"] == "ndif" and f in (args.formats or [])]
        for fmt in m["formats"] + named:
            if args.formats and fmt not in args.formats:
                continue
            todo = [(run, rep) for run in runs for rep in range(args.reps)
                    if job_key(run["run"], m["key"], fmt, rep) not in done]
            plan.append((m, fmt, todo))

    total = sum(len(t) for _, _, t in plan)
    print(f"{len(runs)} lists x {args.reps} rep(s); {total} requests to send "
          f"({len(done)} already in {args.out}).")
    for m, fmt, todo in plan:
        chars = sum(len(json.dumps(build_request(run, fmt)[1])) for run, _ in todo)
        max_out = sum(build_request(run, fmt)[3] for run, _ in todo)
        print(f"  {m['key']:<32} {fmt:<11} {len(todo):>6} requests  "
              f"~{chars / 4 / 1e3:,.0f}k prompt tokens, <= {max_out / 1e3:,.0f}k output tokens")
    if args.dry_run:
        if plan and plan[0][2]:
            m, fmt, todo = plan[0]
            kind, payload, stop, max_tokens = build_request(todo[0][0], fmt)
            print(f"\nExample {fmt} request for {m['key']} (max_tokens={max_tokens}, stop={stop}):\n")
            print(payload if kind == "completion" else payload[0][0]["content"] + "\n[reply starts] " + payload[1]
                  if kind == "chat_prefill" else payload[0]["content"])
        return

    lock = threading.Lock()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.batch:
        run_batches(plan, args, errors_path, done)
        return
    for m, fmt, todo in plan:
        if not todo:
            continue
        try:
            backend = make_backend(m)
        except (ValueError, ImportError, OSError) as e:
            print(f"Skipping {m['key']}: {e}")
            continue
        stats = defaultdict(float)

        def work(job, m=m, fmt=fmt, backend=backend, stats=stats):
            run, rep = job
            kind, payload, stop, max_tokens = build_request(run, fmt)
            meta = base_meta(m, fmt, run["run"], rep, args.temperature)
            t0 = time.time()
            try:
                out = backend.generate(kind, payload, stop, max_tokens, args.temperature, args.seed)
            except Exception as e:
                rec, path = {**meta, "error": f"{type(e).__name__}: {e}"}, errors_path
                stats["errors"] += 1
            else:
                usage = out.get("usage") or {}
                rec = response_record(meta, fmt, out, round(time.time() - t0, 2))
                path = args.out
                stats["ok"] += 1
                stats["prompt_tokens"] += usage.get("prompt_tokens") or 0
                stats["completion_tokens"] += usage.get("completion_tokens") or 0
                stats["cost"] += usage.get("cost") or 0
            with lock:
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n = stats["ok"] + stats["errors"]
                if n % 50 == 0 or n == len(todo):
                    print(f"  {m['key']} {fmt}: {int(n)}/{len(todo)} "
                          f"({int(stats['errors'])} errors)", flush=True)

        print(f"\nRunning {m['key']} ({fmt}): {len(todo)} requests")
        workers = {"hf_local": 1, "ndif": min(args.workers, 4)}.get(m["backend"], args.workers)  # NDIF is shared
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(work, todo))
        cost = f", reported cost ${stats['cost']:.4f}" if stats["cost"] else ""
        print(f"Done {m['key']} ({fmt}): {int(stats['ok'])} ok, {int(stats['errors'])} errors, "
              f"{int(stats['prompt_tokens']):,} prompt + {int(stats['completion_tokens']):,} completion tokens{cost}")
        if stats["errors"]:
            print(f"  Errors are in {errors_path}; rerun the same command to retry them.")


if __name__ == "__main__":
    main()
