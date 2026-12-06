SYSTEM_PROMPT = (
    "Do the two sentences express the same meaning? "
    "Answer with only Yes or No."
)

LABEL_TEXT = {0: "No", 1: "Yes"}

def build_prompt(sentence1: str, sentence2: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Sentence 1: {sentence1}\nSentence 2: {sentence2}",
        },
    ]