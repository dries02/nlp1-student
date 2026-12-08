SYSTEM_PROMPT_PARAPHRASE = (
    "Are the two sentences paraphrases of each other? "
    "Answer with only Yes or No."
)

LABEL_TEXT = {0: "No", 1: "Yes"}


def _format_input(sentence1: str, sentence2: str) -> str:
    return f"Sentence 1: {sentence1}\nSentence 2: {sentence2}"

def build_prompt(sentence1: str, sentence2: str, system_prompt: str) -> list[dict[str, str]]:
    """Build a prompt for zero-shot prompting."""
    return [
        {"role": "system", "content": system_prompt},                       # system gives task instruction
        {"role": "user", "content": _format_input(sentence1, sentence2)},   # user asks question
    ]
