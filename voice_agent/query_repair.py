"""Conservative, vocabulary-backed spelling repair for hybrid search only."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from itertools import product

from voice_agent.lexical import STOPWORDS

# Match whole words, never fragments of an email, URL, code or a number.
_PLAIN = re.compile(r"""(?<!\S)([("'“‘]*)([a-zA-Z]{4,48})(?=[.,!?;:)"'”’]*(?:\s|$))""")
_RUN = re.compile(r"([a-z])\1+")
_STRETCHED = re.compile(r"([a-z])\1{2,}")
_SPELLED = re.compile(r"""(?<!\S)[a-zA-Z](?:-[a-zA-Z]){3,47}(?=[.,!?;:)"'”’]*(?:\s|$))""")


def vocabulary(texts: Iterable[str]) -> frozenset[str]:
    """Use original passages only. Generated summaries must not teach spellings."""
    return frozenset(
        match[2] for text in texts for match in _PLAIN.finditer(text.lower()) if match[2] not in STOPWORDS
    )


def _variants(word: str) -> Iterator[str]:
    # Try one run at a time. Keep a legitimate double letter, e.g. 'coooffee'.
    for run in _RUN.finditer(word):
        for size in range(1, min(3, len(run[0]))):
            yield word[: run.start()] + run[1] * size + word[run.end() :]
    # Two or three stretched sounds ("goooolddd", "cooofffeee"). Try at most
    # eight spellings, preserving genuine doubles like the f and e in coffee.
    count = len(_STRETCHED.findall(word))
    if 2 <= count <= 3:
        for sizes in product((1, 2), repeat=count):
            lengths = iter(sizes)
            yield _STRETCHED.sub(lambda m, it=lengths: m[1] * next(it), word)
    for i in range(len(word) - 1):
        if word[i] != word[i + 1]:
            yield word[:i] + word[i + 1] + word[i] + word[i + 2 :]


def repair_query(question: str, words: frozenset[str]) -> str:
    """Look up a bounded set of candidates per word, independent of corpus size."""
    if not words:
        return question

    def correct(original: str) -> str:
        word = original.lower()
        if (
            word in words
            or word in STOPWORDS
            or (not original.islower() and not original.isupper() and not original.istitle())
        ):
            return original
        matches = {variant for variant in _variants(word) if variant in words}
        if len(matches) != 1:
            return original
        match = matches.pop()
        if original.isupper():
            return match.upper()
        return match.capitalize() if original.istitle() else match

    def spelled(match: re.Match[str]) -> str:
        joined = correct(match[0].replace("-", ""))
        return joined if joined.lower() in words else match[0]

    question = _SPELLED.sub(spelled, question)
    return _PLAIN.sub(lambda m: m[1] + correct(m[2]), question)
