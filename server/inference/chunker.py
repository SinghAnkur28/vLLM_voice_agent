"""Clause chunker: turns a token stream into pieces of text to synthesise.

TTS can only start once it has text, and Kokoro synthesises a clause in one call, so the
first piece decides the time to first audio: it is cut at the first clause punctuation
or after `first_max_words` words, whichever comes first. Later pieces are cut at sentence
ends (or clause punctuation once `max_words` is reached), which sounds more natural and
costs nothing since the first piece is already playing.
"""

from __future__ import annotations

import re

CLAUSE_END = re.compile(r"[,;:—]\s|[.!?…](\s|$)")
SENTENCE_END = re.compile(r"[.!?…](\s|$)")
WORD = re.compile(r"\S+")


class ClauseChunker:
    def __init__(self, first_max_words: int = 6, min_words: int = 2, max_words: int = 25) -> None:
        self.first_max_words, self.min_words, self.max_words = first_max_words, min_words, max_words
        self.buf = ""
        self.emitted = 0

    def _cut(self) -> int | None:
        """Index to cut the buffer at, or None to wait for more text."""
        words = list(WORD.finditer(self.buf))
        if self.emitted == 0:
            for m in CLAUSE_END.finditer(self.buf):
                if len(WORD.findall(self.buf[: m.start() + 1])) >= 1:
                    return m.start() + 1
            if len(words) > self.first_max_words:  # cut before the word that started streaming in
                return words[self.first_max_words].start()
            return None
        for m in SENTENCE_END.finditer(self.buf):
            if len(WORD.findall(self.buf[: m.start() + 1])) >= self.min_words:
                return m.start() + 1
        if len(words) > self.max_words:
            for m in CLAUSE_END.finditer(self.buf):
                if len(WORD.findall(self.buf[: m.start() + 1])) >= self.min_words:
                    return m.start() + 1
            return words[self.max_words].start()
        return None

    def push(self, text: str) -> list[str]:
        self.buf += text
        out = []
        while (i := self._cut()) is not None:
            piece, self.buf = self.buf[:i].strip(), self.buf[i:]
            if piece:
                out.append(piece)
                self.emitted += 1
        return out

    def flush(self) -> list[str]:
        piece, self.buf = self.buf.strip(), ""
        if piece:
            self.emitted += 1
            return [piece]
        return []


def clean_for_speech(text: str) -> str:
    """Drop markdown and emoji the model may emit despite the prompt."""
    text = re.sub(r"[*_`#>]+", "", text)
    text = re.sub(r"[\U0001F300-\U0001FAFF☀-➿]", "", text)
    return re.sub(r"\s+", " ", text).strip()
