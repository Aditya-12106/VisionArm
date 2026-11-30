"""
User-defined sorting task parser.

Parses structured or semi-structured sorting instructions supporting both
numeric quantities (1-10) and written number words ("one"-"ten"), e.g.:
  - "Sort 2 red blocks and 5 blue blocks"
  - "Sort two red blocks and five blue blocks"
  - "Sort one yellow block"
  - "Sort 2 red blocks and five blue blocks"
  - "red: 2, blue: 1"
  - "Sort all available blocks"

Rejects any quantity > MAX_BLOCKS_PER_COLOUR (10) with a clear ValueError.
"""

import re
from src.sorting.scene import BLOCK_COLOURS, MAX_BLOCKS_PER_COLOUR


NUMBER_WORDS: dict[str, int] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}

_QTY_TOKEN = r"(\d+|" + "|".join(NUMBER_WORDS.keys()) + r")"
_COLOUR_TOKEN = r"(" + "|".join(BLOCK_COLOURS) + r")"


def _parse_qty(token: str) -> int:
    if token.isdigit():
        return int(token)
    if token in NUMBER_WORDS:
        return NUMBER_WORDS[token]
    raise ValueError(f"Unsupported quantity '{token}'.")


def parse_sorting_request(instruction: str) -> dict[str, int]:
    """Parse a user sorting instruction into {colour: quantity}.

    Raises ValueError if no valid colour/quantity pairs are found or if any
    requested quantity exceeds MAX_BLOCKS_PER_COLOUR (10).
    """
    text = instruction.strip().lower()
    if not text:
        raise ValueError("Empty sorting instruction.")

    if "all" in text and not any(re.search(rf"\b{c}\b", text) for c in BLOCK_COLOURS):
        return {c: 1 for c in BLOCK_COLOURS}

    requests: dict[str, int] = {}

    # Pattern 1: "<qty> <colour>" e.g. "2 red blocks", "five blue", "one yellow block"
    for m in re.finditer(rf"\b{_QTY_TOKEN}\s+{_COLOUR_TOKEN}\b", text):
        qty = _parse_qty(m.group(1))
        colour = m.group(2)
        if qty <= 0:
            raise ValueError(f"Quantity for '{colour}' must be at least 1 (got {qty}).")
        requests[colour] = requests.get(colour, 0) + qty

    # Pattern 2: "<colour>: <qty>" or "<colour> <qty>" e.g. "red: 2", "blue: five"
    if not requests:
        for m in re.finditer(rf"\b{_COLOUR_TOKEN}\s*[:=]?\s*{_QTY_TOKEN}\b", text):
            colour = m.group(1)
            qty = _parse_qty(m.group(2))
            if qty <= 0:
                raise ValueError(f"Quantity for '{colour}' must be at least 1 (got {qty}).")
            requests[colour] = requests.get(colour, 0) + qty

    # Pattern 3: bare colour names without numbers -> default qty 1 each
    if not requests:
        for colour in BLOCK_COLOURS:
            if re.search(rf"\b{colour}\b", text):
                requests[colour] = 1

    if not requests:
        raise ValueError(
            f"Could not parse any valid colour/quantity from '{instruction}'. "
            f"Supported colours: {', '.join(BLOCK_COLOURS)}."
        )

    for colour, qty in requests.items():
        if qty > MAX_BLOCKS_PER_COLOUR:
            raise ValueError(
                f"Requested {qty} {colour} blocks, which exceeds the maximum capacity "
                f"of {MAX_BLOCKS_PER_COLOUR} blocks per colour."
            )

    return requests
