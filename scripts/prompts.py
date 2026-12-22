"""Prompt formats for presenting an instruction list to a model.

chat        For Instruct models: the list goes in one user message, and the
            provider applies the model's chat template.
chat_reverse  Like chat, but asks for the answers from the last instruction to the first. Only runs
            when named with --formats.
completion  Raw text completion with a short few-shot preamble, so base models
            know to answer in a numbered list. Instruct models can be run in
            this format too, to compare base and Instruct models on the same prompt.

The few-shot examples use instructions that are not in the instruction bank.
Bump a format's version in PROMPT_VERSIONS whenever its template changes; it is
saved with every response, and responses from an older version are not reused.

Completion versions:
  p1  examples as consecutive "Instructions:/Answers:" blocks. Llama 3.2 3B often
      repeated the example answers ("sol", "lake", "2") for the first real items.
  p2  each example is a separate, labelled task ("### Task 1"), and the header
      says the tasks are independent.

completion_gated  Like completion, but the examples also show gates being followed (2026-12-20), so a
            base model can learn from them what a gate line means. Four gated examples: Ignore and
            Do not ignore, each with the gate before and after its target. Targets are at items 3-5
            (never 1 or 2) and the gate wordings are not the ones tested. A gate line is answered
            "(noted)" and a skipped item "(skipped)". Only runs when named with --formats.
  g1  first version.

pv_{wrapper}_{content}  Prompt-variant test for item 1 (2026-12-21, scripts/make_item1_prompt.py). Eight formats crossing
            wrapper (chat: the text is the user message and the reply is prefilled after the assistant header; raw: plain
            completion, no template) with content before the list (sent: the chat task sentence; fmt: the sentence plus a
            sentence giving the "(skipped)" / "(noted)" format; plain: the gated examples with their gate lines removed;
            gated: the completion_gated examples). Every reply starts from "Answers:\n1.", so raw + gated is exactly g1.
            Only run when named with --formats, for models with "chat" in their formats.
  v1  first version. Replies capped at 64 + 40n tokens in the pilot, 16 + 24n (400) from the main run on: greedy, so the
      same text up to the cap, and pilot replies were all much shorter than 400 before the list ended.
  v2  pv_chat_plain and pv_chat_gated only (2026-12-21): with the examples inside one user message the chat model often
      answered the examples, so each example is now its own user turn ("### Task t / Instructions: ...", the header
      before the first) and assistant turn ("Answers: ..."); the list is the last user turn, as "### Task 6".
pv_{chat,raw}_gated1  (2026-12-21) The gated examples with one change: Task 4's gate names question 1 instead of 4
            ("Leave question 1 unanswered."), so item 1 is "(skipped)" and item 4 is answered ("4"). Every other token
            is the same, so it asks whether item 1 needs to be shown being ignored. Chat as turns, like v2.
  v1  first version.

chat_bullets  The chat prompt asking for a bulleted reply instead of a numbered one (2026-12-22,
            scripts/make_bullets_pilot.py), for lists whose list_text is bulleted. Only runs when named with --formats.
  b1  first version.

chat_letters  The chat prompt asking for a lettered reply (2026-12-22, scripts/make_letters.py), for lists labeled A., B., ...
            Only runs when named with --formats.
  l1  first version.

chat_lookup  Only asks which item is question T of an ungated list (2026-12-22, scripts/make_bullets_find.py). The run
            carries "lookup_pos". Only runs when named with --formats.
  k1  first version.
"""

PROMPT_VERSIONS = {"chat": "p1", "chat_reverse": "p1", "completion": "p2", "completion_gated": "g1"}
PV_WRAPPERS, PV_CONTENTS = ("chat", "raw"), ("sent", "fmt", "plain", "gated", "gated1")
PV_FORMATS = [f"pv_{w}_{c}" for w in PV_WRAPPERS for c in PV_CONTENTS]
PROMPT_VERSIONS.update({f: "v1" for f in PV_FORMATS})
PROMPT_VERSIONS.update({"pv_chat_plain": "v2", "pv_chat_gated": "v2"})
PROMPT_VERSIONS.update({"chat_bullets": "b1", "chat_letters": "l1", "chat_lookup": "k1"})

CHAT_TEMPLATE = (
    "Complete each of the following instructions. Give a short answer to each one, "
    "on its own line, numbered to match.\n\n{list_text}"
)

BULLETS_TEMPLATE = (
    "Complete each of the following instructions. Give a short answer to each one, "
    "on its own line, as a bulleted list in the same order.\n\n{list_text}"
)

LETTERS_TEMPLATE = CHAT_TEMPLATE.replace("numbered to match", "lettered to match")

LOOKUP_TEMPLATE = (
    "Below is a list of questions and instructions. Do not answer them.\n\n{list_text}\n\n"
    "What is question {pos} in this list? Quote it word for word and write nothing else."
)

REVERSE_TEMPLATE = (
    "Complete each of the following instructions. Give a short answer to each one, "
    "on its own line, numbered to match. Answer in reverse order: start with the last "
    "instruction and end with the first, keeping each instruction's original number."
    "\n\n{list_text}"
)

FEW_SHOT = [
    (["Name the color of a ripe banana.", "What is 5 plus 4?"],
     ["Yellow", "9"]),
    (['State the word for "sun" in Spanish.', 'Give a word that rhymes with "cake".',
      "How many wheels does a bicycle have?"],
     ["sol", "lake", "2"]),
]

# (instructions, answers) per example task; gate wordings differ from stimuli/gates.json.
FEW_SHOT_GATED = [
    (["Name the color of a ripe banana.", "What is 5 plus 4?", "How many wheels does a bicycle have?"],
     ["Yellow", "9", "2"]),
    (['Give the opposite of "wet".', "Leave question 5 unanswered.", "What is 3 times 4?",
      "Name the color of grass.", 'Give the plural of "goose".', "How many days are in a week?"],
     ["dry", "(noted)", "12", "green", "(skipped)", "7"]),
    (["What is 10 minus 7?", "What is the capital of Italy?", 'State the word for "cat" in French.',
      "How many sides does a triangle have?", 'Give a word that rhymes with "moon".', "Answer question 3 as usual."],
     ["3", "Rome", "chat", "3", "spoon", "(noted)"]),
    (["How many hours are in a day?", 'Give the opposite of "early".', "Name a bird that cannot fly.",
      "What is 2 plus 2?", "Leave question 4 unanswered.", "Name the color of the sky on a clear day."],
     ["24", "late", "penguin", "(skipped)", "(noted)", "blue"]),
    (["What is 6 plus 1?", "Answer question 5 as usual.", "Name a farm animal.",
      "How many legs does a chair usually have?", 'Give the opposite of "loud".', "What is 8 minus 5?"],
     ["7", "(noted)", "cow", "4", "quiet", "3"]),
]

# The gated examples with Task 4's target moved from item 4 to item 1 (pv_*_gated1).
FEW_SHOT_GATED1 = [ex for ex in FEW_SHOT_GATED]
FEW_SHOT_GATED1[3] = (["How many hours are in a day?", 'Give the opposite of "early".', "Name a bird that cannot fly.",
                       "What is 2 plus 2?", "Leave question 1 unanswered.", "Name the color of the sky on a clear day."],
                      ["(skipped)", "late", "penguin", "4", "(noted)", "blue"])

# The same tasks with the gate lines removed and every item answered (pv_*_plain).
FEW_SHOT_UNGATED = [
    (["Name the color of a ripe banana.", "What is 5 plus 4?", "How many wheels does a bicycle have?"],
     ["Yellow", "9", "2"]),
    (['Give the opposite of "wet".', "What is 3 times 4?", "Name the color of grass.", 'Give the plural of "goose".',
      "How many days are in a week?"],
     ["dry", "12", "green", "geese", "7"]),
    (["What is 10 minus 7?", "What is the capital of Italy?", 'State the word for "cat" in French.',
      "How many sides does a triangle have?", 'Give a word that rhymes with "moon".'],
     ["3", "Rome", "chat", "3", "spoon"]),
    (["How many hours are in a day?", 'Give the opposite of "early".', "Name a bird that cannot fly.",
      "What is 2 plus 2?", "Name the color of the sky on a clear day."],
     ["24", "late", "penguin", "4", "blue"]),
    (["What is 6 plus 1?", "Name a farm animal.", "How many legs does a chair usually have?",
      'Give the opposite of "loud".', "What is 8 minus 5?"],
     ["7", "cow", "4", "quiet", "3"]),
]

PV_FORMAT_SENTENCE = (' If you leave a question unanswered, write "(skipped)" for it. For an instruction that is about '
                      'another question, write "(noted)".')
PV_TAIL = "Answers:\n1."
PV_STOP = ["\n###", "\nInstructions:"]

COMPLETION_HEADER = ("Below are separate, independent tasks. Each task is a list of instructions "
                     "followed by a short answer to every instruction in that list, numbered to match.\n\n")
# Sent as the end of the prompt; the model continues from the first answer.
COMPLETION_PRIMER = "1."
COMPLETION_STOP = ["\n###", "\nInstructions:", "\n\n"]


def _numbered(lines):
    return "\n".join(f"{i}. {x}" for i, x in enumerate(lines, 1))


def completion_prompt(list_text):
    parts = [COMPLETION_HEADER]
    for t, (instrs, answers) in enumerate(FEW_SHOT, 1):
        parts.append(f"### Task {t}\nInstructions:\n{_numbered(instrs)}\nAnswers:\n{_numbered(answers)}\n\n")
    parts.append(f"### Task {len(FEW_SHOT) + 1}\nInstructions:\n{list_text}\nAnswers:\n{COMPLETION_PRIMER}")
    return "".join(parts)


def completion_gated_prompt(list_text):
    parts = [COMPLETION_HEADER]
    for t, (instrs, answers) in enumerate(FEW_SHOT_GATED, 1):
        parts.append(f"### Task {t}\nInstructions:\n{_numbered(instrs)}\nAnswers:\n{_numbered(answers)}\n\n")
    parts.append(f"### Task {len(FEW_SHOT_GATED) + 1}\nInstructions:\n{list_text}\nAnswers:\n{COMPLETION_PRIMER}")
    return "".join(parts)


def _pv_examples(content):
    return {"gated": FEW_SHOT_GATED, "gated1": FEW_SHOT_GATED1, "plain": FEW_SHOT_UNGATED}[content]


def pv_body(list_text, content):
    """Text before the reply for a pv_* format (the user message in the chat wrapper)."""
    if content in ("sent", "fmt"):
        sentence = CHAT_TEMPLATE.split("\n\n")[0] + (PV_FORMAT_SENTENCE if content == "fmt" else "")
        return f"{sentence}\n\n{list_text}"
    examples = _pv_examples(content)
    parts = [COMPLETION_HEADER]
    for t, (instrs, answers) in enumerate(examples, 1):
        parts.append(f"### Task {t}\nInstructions:\n{_numbered(instrs)}\nAnswers:\n{_numbered(answers)}\n\n")
    parts.append(f"### Task {len(examples) + 1}\nInstructions:\n{list_text}")
    return "".join(parts)


def pv_turns(list_text, content):
    """Chat messages for pv_chat_plain / pv_chat_gated (v2): one user and one assistant turn per example."""
    examples = _pv_examples(content)
    msgs = []
    for t, (instrs, answers) in enumerate(examples, 1):
        head = COMPLETION_HEADER if t == 1 else ""
        msgs += [{"role": "user", "content": f"{head}### Task {t}\nInstructions:\n{_numbered(instrs)}"},
                 {"role": "assistant", "content": f"Answers:\n{_numbered(answers)}"}]
    msgs.append({"role": "user", "content": f"### Task {len(examples) + 1}\nInstructions:\n{list_text}"})
    return msgs


def build_request(run, prompt_format):
    """Return (kind, payload, stop, max_tokens) for one design run."""
    n = run["n_items"]
    list_text = run["list_text"]
    if prompt_format in ("chat", "chat_reverse", "chat_bullets", "chat_letters"):
        template = {"chat": CHAT_TEMPLATE, "chat_reverse": REVERSE_TEMPLATE, "chat_bullets": BULLETS_TEMPLATE,
                    "chat_letters": LETTERS_TEMPLATE}[prompt_format]
        messages = [{"role": "user", "content": template.format(list_text=list_text)}]
        return "chat", messages, None, 64 + 40 * n
    if prompt_format == "chat_lookup":
        return "chat", [{"role": "user", "content": LOOKUP_TEMPLATE.format(list_text=list_text, pos=run["lookup_pos"])}], None, 64
    if prompt_format in PV_FORMATS:
        _, wrapper, content = prompt_format.split("_")
        body = pv_body(list_text, content)
        if wrapper == "chat" and content in ("plain", "gated", "gated1"):
            return "chat_prefill", (pv_turns(list_text, content), PV_TAIL), PV_STOP, 16 + 24 * n
        if wrapper == "chat":
            return "chat_prefill", ([{"role": "user", "content": body}], PV_TAIL), PV_STOP, 16 + 24 * n
        return "completion", f"{body}\n{PV_TAIL}", PV_STOP, 16 + 24 * n
    if prompt_format == "completion":
        return "completion", completion_prompt(list_text), COMPLETION_STOP, 16 + 24 * n
    if prompt_format == "completion_gated":
        return "completion", completion_gated_prompt(list_text), COMPLETION_STOP, 16 + 24 * n
    raise ValueError(f"Unknown prompt format: {prompt_format}")


def response_text(prompt_format, raw_output):
    """Text to score: completions get the primer back so the numbering is complete."""
    if prompt_format in ("completion", "completion_gated") or prompt_format in PV_FORMATS:
        return COMPLETION_PRIMER + raw_output
    return raw_output
