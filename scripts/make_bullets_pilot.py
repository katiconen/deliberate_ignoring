"""Does ignoring survive a bulleted list? Pilot on 8B Instruct (behaviour only, 2026-12-22).

The 120 lists of designs/ndif_ignore_pilot.jsonl (all 30 gate/target position pairs; Ignore and Do not ignore) with
"- " in place of "1. ", "2. ", ... The gate still names its target by number ("Ignore question 4."). Two prompts:
  chat          unchanged, so the reply is still asked for "numbered to match"
  chat_bullets  asks for a bulleted reply, so no number appears anywhere but in the gate

    python scripts/make_bullets_pilot.py             # designs/bullets_pilot.jsonl
    python scripts/run_models.py --design designs/bullets_pilot.jsonl --models ndif-llama-3.1-8b-instruct --formats chat chat_bullets --workers 4 --out results/bullets_pilot.jsonl
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sample_instructions import format_list  # noqa: E402

SRC, OUT = Path("designs/ndif_ignore_pilot.jsonl"), Path("designs/bullets_pilot.jsonl")

rows = [json.loads(line) for line in SRC.read_text(encoding="utf-8").splitlines() if line.strip()]
for r in rows:
    assert r["list_text"] == format_list(r["items"], "numbered"), r["run"]
    r["list_text"], r["list_style"] = format_list(r["items"], "bulleted"), "bulleted"
OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
print(f"{len(rows)} lists -> {OUT}\n\n{rows[0]['list_text']}")
