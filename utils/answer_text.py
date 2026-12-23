"""Read the reply of the answer model."""

import re


def split_answer(text):
    """The model replies "Answer: ... Source: 2". Returns the answer and the page place (1 to 5)."""
    source = re.search(r"\bsource:\D*(\d+)", text, flags=re.IGNORECASE)
    answer = re.split(r"\s*\bsource:", text, flags=re.IGNORECASE)[0]
    answer = re.sub(r"^\s*answer:\s*", "", answer, flags=re.IGNORECASE).strip()
    place = int(source.group(1)) if source else None
    return answer, place
