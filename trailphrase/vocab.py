"""Shared phrase vocabulary (design: Shared phrase vocabulary, P3).

Phrases are learned from decision-token strings of routes on TRAINING canvases by repeatedly merging the
most frequent adjacent pair of symbols (byte-pair style), up to a target vocabulary size V. Codes are
Huffman codes from how often each phrase is used when the training corpus is parsed optimally.
V counts every symbol: the 7 base tokens, the segment separator and the learned phrases.
"""
from __future__ import annotations

import heapq
import json
import math
from collections import Counter
from dataclasses import dataclass, field

from .nav import BASE_TOKENS, SEP


UNKNOWN_BITS = 8.0       # escape + rank index for a decision token outside the vocabulary


@dataclass
class Vocab:
    phrases: list                              # list of tuples of base tokens (length 1 = base token)
    code_len: dict = field(default_factory=dict)   # tuple -> bits; SEP stored under (SEP,)
    max_len: int = 1

    @property
    def size(self) -> int:
        return len(self.phrases) + 1           # + separator

    def bits_sep(self) -> float:
        return self.code_len[(SEP,)]

    def parse(self, tokens):
        """Fewest-bits cover of a token list by phrases (dynamic programming). Returns (bits, pieces).
        A single token the vocabulary does not hold (a rank beyond A4 at a fork with 6+ branches, very rare) is coded
        with an escape of UNKNOWN_BITS instead of failing (v1 crashed here during leave-one-family-out)."""
        n = len(tokens)
        best = [0.0] + [math.inf] * n
        back = [None] * (n + 1)
        for k in range(1, n + 1):
            for L in range(1, min(self.max_len, k) + 1):
                w = tuple(tokens[k - L:k])
                c = self.code_len.get(w)
                if c is None and L == 1:
                    c = UNKNOWN_BITS
                if c is not None and best[k - L] + c < best[k]:
                    best[k] = best[k - L] + c
                    back[k] = w
        pieces, k = [], n
        while k > 0:
            w = back[k]
            pieces.append(w)
            k -= len(w)
        return best[n], pieces[::-1]

    def storage_bits(self) -> float:
        """One-time cost of storing the vocabulary + code table (each phrase as base-token string)."""
        b_tok = math.log2(len(BASE_TOKENS))
        total = 0.0
        for p in self.phrases:
            total += 4 + b_tok * len(p) + 5        # length field, tokens, code length field
        return total + 5

    def to_json(self) -> str:
        return json.dumps({"phrases": ["+".join(p) for p in self.phrases],
                           "code_len": {"+".join(k): v for k, v in self.code_len.items()}})

    @staticmethod
    def from_json(s: str) -> "Vocab":
        d = json.loads(s)
        phrases = [tuple(p.split("+")) for p in d["phrases"]]
        code = {tuple(k.split("+")): v for k, v in d["code_len"].items()}
        return Vocab(phrases, code, max(len(p) for p in phrases))


def huffman_lengths(freq: dict) -> dict:
    items = [(f, i, k) for i, (k, f) in enumerate(freq.items())]
    if len(items) == 1:
        return {items[0][2]: 1.0}
    heap = [(f, i, [k]) for f, i, k in items]
    heapq.heapify(heap)
    depth = {k: 0 for _, _, k in items}
    cnt = len(items)
    while len(heap) > 1:
        f1, _, a = heapq.heappop(heap)
        f2, _, b = heapq.heappop(heap)
        for k in a + b:
            depth[k] += 1
        cnt += 1
        heapq.heappush(heap, (f1 + f2, cnt, a + b))
    return {k: float(v) for k, v in depth.items()}


def corpus_bits(voc: "Vocab", corpus, sep_rate: float) -> float:
    return sum(voc.parse(s)[0] for s in corpus) + sep_rate * sum(len(s) for s in corpus) * voc.bits_sep()


def ideal_lengths(freq: dict) -> dict:
    """Arithmetic-coding code lengths, -log2(p), from smoothed usage counts."""
    tot = float(sum(freq.values()))
    return {k: -math.log2(v / tot) for k, v in freq.items()}


CODING = "arith"          # "arith" (default, ideal code lengths) or "huffman"


def _recode(phrases, corpus, sep_rate, coding=None):
    coding = coding or CODING
    voc = Vocab(list(phrases), {p: 1.0 for p in phrases}, max(len(p) for p in phrases))
    voc.code_len[(SEP,)] = 1.0
    for _ in range(2):        # parse with current codes, recount usage, rebuild Huffman codes
        use = Counter({p: 1 for p in phrases})            # +1 smoothing: every phrase stays codable
        n_dec = 0
        for s in corpus:
            _, pieces = voc.parse(s)
            use.update(pieces)
            n_dec += len(s)
        use[(SEP,)] = max(1, int(sep_rate * n_dec))
        voc.code_len = huffman_lengths(dict(use)) if coding == "huffman" else ideal_lengths(dict(use))
    return voc


def learn_vocab(corpus, V: int, sep_rate: float = 0.33, candidates: int = 8, max_phrase: int = 8,
                coding: str | None = None) -> Vocab:
    """Minimum-description-length phrase learning.
    corpus: list of decision-token lists (training canvases only). V: total symbols incl. base tokens and separator.
    Each step tries the `candidates` most frequent adjacent pairs of the current parse and keeps the merge that
    most reduces total corpus bits plus the one-time cost of storing the new phrase; stops at V or when no merge pays."""
    phrases = [(t,) for t in BASE_TOKENS]
    voc = _recode(phrases, corpus, sep_rate, coding)
    cur = corpus_bits(voc, corpus, sep_rate) + voc.storage_bits()
    while len(phrases) + 1 < V:
        pairs = Counter()
        for s in corpus:
            _, pieces = voc.parse(s)
            for a, b in zip(pieces, pieces[1:]):
                if len(a) + len(b) <= max_phrase and a + b not in phrases:
                    pairs[a + b] += 1
        best = None
        for cand, c in pairs.most_common(candidates):
            if c < 2:
                break
            v2 = _recode(phrases + [cand], corpus, sep_rate, coding)
            tot = corpus_bits(v2, corpus, sep_rate) + v2.storage_bits()
            if tot < cur and (best is None or tot < best[0]):
                best = (tot, cand, v2)
        if best is None:
            break
        cur, cand, voc = best
        phrases.append(cand)
    return voc
