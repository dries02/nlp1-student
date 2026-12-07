SYSTEM_PROMPT_SAME_MEANING = (
    "Do the two sentences express the same meaning? "
    "Answer with only Yes or No."
)

SYSTEM_PROMPT_PARAPHRASE = (
    "Are the two sentences paraphrases of each other? "
    "Answer with only Yes or No."
)

SYSTEM_PROMPTS = {
    "same_meaning": SYSTEM_PROMPT_SAME_MEANING,
    "paraphrase": SYSTEM_PROMPT_PARAPHRASE,
}

LABEL_TEXT = {0: "No", 1: "Yes"}


def _format_input(sentence1: str, sentence2: str) -> str:
    return f"Sentence 1: {sentence1}\nSentence 2: {sentence2}"

def build_prompt(
        sentence1: str,
        sentence2: str,
        system_prompt: str,
        demonstrations: list[tuple[str, str, int]] | None = None,
    ) -> list[dict[str, str]]:
    """Build a prompt for zero-shot or few-shot prompting."""
    prompt = [{"role": "system", "content": system_prompt}]         # system gives task instruction

    for s1, s2, label in demonstrations or []:                      # few-shot
        prompt.extend([
            {"role": "user", "content": _format_input(s1, s2)},     # user gives example input
            {"role": "assistant", "content": LABEL_TEXT[label]},    # assistant gives example gold answer
        ])

    prompt.append(
        {"role": "user", "content": _format_input(sentence1, sentence2)}    # user asks question
    )

    return prompt
