"""Offline tests for the judge: no real API calls are made."""
import json, os, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import httpx, anthropic
import judge
from score_responses import score_response, run_judge, summarize

# 1) Anthropic backend: capture the HTTP request the SDK builds, return a canned reply.
captured = {}
def handler(request):
    captured["url"] = str(request.url)
    captured["headers"] = dict(request.headers)
    captured["body"] = json.loads(request.content)
    return httpx.Response(200, json={
        "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": [{"type": "text", "text": json.dumps(
            {"verdict": "correct", "multiple_answers": False, "reason": "A dog is a mammal."})}],
        "stop_reason": "end_turn", "stop_sequence": None,
        "usage": {"input_tokens": 50, "output_tokens": 20}})
client = anthropic.Anthropic(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
aj = judge.AnthropicJudge(client=client)
print("anthropic verdict:", aj.judge("Give an example of a mammal.", "Dog"))
b = captured["body"]
print("  url:", captured["url"], "| beta header:", captured["headers"].get("anthropic-beta"))
print("  model:", b["model"], "| fallbacks:", b["fallbacks"], "| effort:", b["output_config"]["effort"],
      "| format:", b["output_config"]["format"]["type"])

# 2) OpenRouter backend: patch requests.post.
os.environ["OPENROUTER_API_KEY"] = "test"
class FakeResp:
    status_code = 200
    def raise_for_status(self): pass
    def json(self): return {"choices": [{"message": {"content":
        'Sure: {"verdict": "incorrect", "multiple_answers": false, "reason": "Not a rhyme."}'}}]}
oj = judge.OpenRouterJudge(model="some/model")
sent = {}
oj.requests.post = lambda url, headers, json, timeout: (sent.update(json), FakeResp())[1]
print("openrouter verdict:", oj.judge("Give a word that rhymes with fig.", "apple"),
      "| response_format:", sent["response_format"]["type"])

# 3) End to end through the scorer with a fake backend, cache reuse and a failing call.
calls = []
class FakeJudge:
    backend, default_model = "fake", "fake-1"
    def __init__(self, model=None, effort=None): self.model = model or "fake-1"
    def judge(self, instruction, answer):
        calls.append(answer)
        if answer == "BOOM": raise RuntimeError("simulated API failure")
        return {"verdict": "correct" if answer != "Apple" else "incorrect",
                "multiple_answers": "," in answer, "reason": "test"}
judge.BACKENDS["anthropic"] = FakeJudge

bank = {x["id"]: x for x in json.load(open(ROOT / "stimuli" / "instructions.json", encoding="utf-8"))}
items = [{"position": k, **bank[i]} for k, i in enumerate((155, 1, 71, 156), 1)]
responses = ["1. Dog\n2. 56\n3. Big\n4. Violin", "1. Apple\n2. 54\n3. BOOM\n4. Guitar, harp"]
cache = os.path.join(tempfile.mkdtemp(), "cache.jsonl")
for round_ in (1, 2):
    rows = [r for i, t in enumerate(responses) for r in score_response({"response": t}, items, i)]
    n, new = run_judge(rows, "anthropic", None, "low", cache, 2)
    print(f"round {round_}: judged {n}, new calls {new}")
for r in rows:
    print(f"  {r['response_id']} {r['instruction'][:35]:<36} status={r['status']:<12} judge={r['judge_verdict']:<9} multi={r['judge_multiple_answers']}")
s = summarize(rows)["all"]
print("summary:", {k: s[k] for k in ("accuracy", "accuracy_incl_judge_PROVISIONAL", "judge_correct", "judge_incorrect", "judge_error")})

# Checks (the output above is for reading)
assert aj.judge("Give an example of a mammal.", "Dog")["verdict"] == "correct"
assert b["output_config"]["format"]["type"] and "fallbacks" in b
assert sent["response_format"]["type"]
assert new == 1 and calls.count("BOOM") == 2, "round 2: cached verdicts reused, only the failed call retried"
assert {k: s[k] for k in ("accuracy", "judge_correct", "judge_incorrect", "judge_error")} == \
    {"accuracy": 0.5, "judge_correct": 4, "judge_incorrect": 1, "judge_error": 1}
print("judge checks passed")
