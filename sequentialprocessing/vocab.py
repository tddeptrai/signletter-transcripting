from __future__ import annotations

import string
from collections.abc import Iterable

BLANK = 0
# ID 0 remains the CTC blank. Character IDs are space, A-Z, &, apostrophe, period, @.
CHARS = " " + string.ascii_uppercase + "&'.@"
CHAR_TO_ID = {char: index for index, char in enumerate(CHARS, start=1)}
ID_TO_CHAR = {index: char for char, index in CHAR_TO_ID.items()}
NUM_CLASSES = len(CHARS) + 1  # CTC blank + 31 output characters = 32 classes


def encode(text: str) -> list[int]:
    """Encode a transcription as CTC targets (blank is never in a target)."""
    normalized = text.upper()
    unknown = sorted(set(normalized) - set(CHAR_TO_ID))
    if unknown:
        raise ValueError(f"Unsupported character(s) in transcription: {unknown!r}")
    return [CHAR_TO_ID[char] for char in normalized]


def ids_to_text(ids: Iterable[int]) -> str:
    """Decode CTC character IDs to text, omitting blank IDs."""
    chars: list[str] = []
    for value in ids:
        index = int(value)
        if index == BLANK:
            continue
        try:
            chars.append(ID_TO_CHAR[index])
        except KeyError as exc:
            raise ValueError(f"Invalid CTC character ID: {index}") from exc
    return "".join(chars)
