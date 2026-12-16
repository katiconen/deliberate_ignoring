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
"""

PROMPT_VERSIONS = {"chat": "p1", "chat_reverse": "p1", "completion": "p2"}

CHAT_TEMPLATE = (
    "Complete each of the following instructions. Give a short answer to each one, "
    "on its own line, numbered to match.\n\n{list_text}"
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


def build_request(run, prompt_format):
    """Return (kind, payload, stop, max_tokens) for one design run."""
    n = run["n_items"]
    list_text = run["list_text"]
    if prompt_format in ("chat", "chat_reverse"):
        template = CHAT_TEMPLATE if prompt_format == "chat" else REVERSE_TEMPLATE
        messages = [{"role": "user", "content": template.format(list_text=list_text)}]
        return "chat", messages, None, 64 + 40 * n
    if prompt_format == "completion":
        return "completion", completion_prompt(list_text), COMPLETION_STOP, 16 + 24 * n
    raise ValueError(f"Unknown prompt format: {prompt_format}")


def response_text(prompt_format, raw_output):
    """Text to score: completions get the primer back so the numbering is complete."""
    if prompt_format == "completion":
        return COMPLETION_PRIMER + raw_output
    return raw_output
